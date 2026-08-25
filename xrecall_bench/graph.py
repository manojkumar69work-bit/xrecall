"""The service dependency DAG, entity linking, and traversal-augmented retrieval.

Honest framing, and it belongs in the README too: this is NOT a GraphRAG reimplementation and
should not be called one. It is structured filtering plus traversal over a graph that already
exists in `services.json`, and it helps on exactly two families. The per-family ablation showing
where it does nothing is worth more than a bigger average — if it moves all eight families,
there is a leak.

WHY THE CATALOG IS BUILT HERE AND NOT IN corpus.py
--------------------------------------------------
The entity universe is a *graph* property, not a text property. `corpus.py` renders facts into
prose; this file decides which entities exist, how they depend on each other, and which cohort
each one belongs to. Keeping that separation means the cohort split (questions.py) and the
traversal that produces family-3 gold answers read from one structure, and a corpus regeneration
cannot silently disagree with the graph the answers were computed on.

ENTITY LINEAGE IS SHARED WITH X-WORLD, DELIBERATELY
---------------------------------------------------
Team names, service names, tiers and the intra-team edges are the same as `xworld/xworld_env/
seed.py`, because Part 10 backs X-World's `search_runbooks` with this stack — a separate entity
universe would make that bridge table meaningless. X-World's `rl` cohort maps to this project's
`dev`, so the cohort boundaries are identical in both repos. That alignment is load-bearing for
the bridge, not cosmetic: the reranker and the fine-tuned bi-encoder here are trained on `train`
entities, and the bridge evaluates X-World's frozen `test` tasks (catalog, fraud). If those
teams landed in this project's train cohort, every row of the bridge table would be inflated by
entity memorisation and nothing would look wrong.

ONE DELIBERATE DIVERGENCE FROM X-WORLD
--------------------------------------
X-World's cross-team edge rule (`partner = peers[TEAMS.index(team) % len(peers)]`) produces a
*cycle* within each split — in train, checkout→payments→inventory→ledger→media→identity→
search→checkout. That is invisible there because its tools only ever walk one hop. Here it would
be fatal: at two hops a cyclic split collapses to "almost every service in the cohort", and
family 3 stops discriminating between retrievers entirely. So cross-team edges are laid down as
an explicit acyclic chain in cohort order, with no wraparound, and `assert_acyclic()` proves it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from random import Random

# ── Entity cohorts, inherited from X-World ────────────────────────────────────────────────────
# X-World's TEAM_SPLITS with `rl` renamed `dev`. Do not re-partition: see the module docstring.
TEAM_SPLITS: dict[str, str] = {
    "payments": "train", "checkout": "train", "search": "train", "identity": "train",
    "media": "train", "ledger": "train", "inventory": "train",
    "notify": "dev", "pricing": "dev", "shipping": "dev",
    "catalog": "test", "fraud": "test",
}
TEAMS: tuple[str, ...] = tuple(TEAM_SPLITS)
SPLITS: tuple[str, ...] = ("train", "dev", "test")

# Five services per team = 60, the Part 2 target. The first three suffixes and their tiers are
# X-World's exactly, so its 36 services appear here under the same names with the same tiers;
# `cache` and `scheduler` are additions, which act as extra distractors for retrieval and extend
# the dependency chains deep enough that a two-hop question is genuinely two hops.
SERVICE_SUFFIXES: tuple[str, ...] = ("api", "worker", "gateway", "cache", "scheduler")

# Exactly one tier-1 per team, as in X-World: tier-1 is what the paging policy escalates on, so
# every cohort must contain one or family 3's "which tier-1 services page" has no positive case.
SUFFIX_TIER: dict[str, int] = {"api": 1, "worker": 2, "gateway": 3, "cache": 2, "scheduler": 3}

# Intra-team edges, `(downstream_suffix, upstream_suffix, criticality)` where *downstream depends
# on upstream* — i.e. taking the upstream down is what breaks the downstream. The first three are
# X-World's; the last three extend the chain so that api ⇢ cache ⇢ scheduler and
# api ⇢ gateway ⇢ worker ⇢ scheduler are real two- and three-hop paths.
#
# Acyclic by construction under the suffix order api > gateway > cache > worker > scheduler.
INTRA_TEAM_EDGES: tuple[tuple[str, str, str], ...] = (
    ("api", "worker", "critical"),
    ("api", "gateway", "degraded"),
    ("gateway", "worker", "critical"),
    ("api", "cache", "critical"),
    ("worker", "scheduler", "degraded"),
    ("cache", "scheduler", "critical"),
)

# Human-typed forms of a service name. On-call engineers write all of these, and the thread
# generator in corpus.py uses the abbreviated ones on purpose — that is a large part of why BM25
# loses on the threads store while dense retrieval wins.
TEAM_ABBREV: dict[str, str] = {
    "payments": "pay", "checkout": "chk", "search": "srch", "identity": "idp",
    "media": "med", "ledger": "ldg", "inventory": "inv", "notify": "ntf",
    "pricing": "prc", "shipping": "shp", "catalog": "cat", "fraud": "frd",
}

DIRECTIONS: tuple[str, ...] = ("dependents", "dependencies")


@dataclass(frozen=True)
class Service:
    """One node of the DAG. `split` is the cohort the entity belongs to, fixed here and nowhere
    else — questions.py routes questions by it rather than re-deriving a partition."""

    service_id: str          # canonical name, e.g. "payments-api" — also the entity id
    team: str
    tier: int                # 1 | 2 | 3
    split: str               # train | dev | test
    rotation: str
    rotation_hours: str      # 24x7 | business
    repo: str


@dataclass
class Catalog:
    """The service graph: nodes, edges, aliases, and the adjacency both directions.

    Edges are `(downstream, upstream, criticality)` and mean **downstream depends on upstream**.
    Every accessor returns a sorted list rather than a set — set iteration order is not stable
    across runs for str hashing under PYTHONHASHSEED, and this structure feeds the corpus
    generator, so an unstable order here becomes a non-deterministic corpus hash.
    """

    services: dict[str, Service] = field(default_factory=dict)
    edges: tuple[tuple[str, str, str], ...] = ()
    aliases: dict[str, str] = field(default_factory=dict)   # alias -> service_id
    _upstreams: dict[str, list[str]] = field(default_factory=dict, repr=False)
    _downstreams: dict[str, list[str]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.reindex()

    def reindex(self) -> None:
        self._upstreams = {sid: [] for sid in self.services}
        self._downstreams = {sid: [] for sid in self.services}
        for downstream, upstream, _crit in self.edges:
            self._upstreams.setdefault(downstream, []).append(upstream)
            self._downstreams.setdefault(upstream, []).append(downstream)
        for table in (self._upstreams, self._downstreams):
            for sid in table:
                table[sid] = sorted(table[sid])

    # ── adjacency ─────────────────────────────────────────────────────────────────────────────
    def dependencies_of(self, service_id: str) -> list[str]:
        """What this service needs to stay up (one hop)."""
        return list(self._upstreams.get(service_id, ()))

    def dependents_of(self, service_id: str) -> list[str]:
        """What breaks if this service goes down (one hop)."""
        return list(self._downstreams.get(service_id, ()))

    def criticality(self, downstream: str, upstream: str) -> str | None:
        for d, u, crit in self.edges:
            if d == downstream and u == upstream:
                return crit
        return None

    def ids(self, *, split: str | None = None) -> list[str]:
        return sorted(s for s in self.services if split is None or self.services[s].split == split)

    def by_team(self, team: str) -> list[str]:
        return sorted(s for s in self.services if self.services[s].team == team)

    def tier_of(self, service_id: str) -> int:
        return self.services[service_id].tier

    def split_of(self, service_id: str) -> str:
        return self.services[service_id].split

    # ── integrity ─────────────────────────────────────────────────────────────────────────────
    def assert_acyclic(self) -> None:
        """Kahn's algorithm. See the module docstring for why this is asserted rather than assumed.

        A cycle here does not raise anywhere else in the project — `traverse` guards against
        revisits, so it would quietly return a much larger set and family 3 would silently stop
        discriminating between retrievers.
        """
        indegree = {sid: len(self._upstreams.get(sid, ())) for sid in self.services}
        queue = sorted(s for s, d in indegree.items() if d == 0)
        seen = 0
        while queue:
            node = queue.pop(0)
            seen += 1
            for down in self._downstreams.get(node, ()):
                indegree[down] -= 1
                if indegree[down] == 0:
                    queue.append(down)
            queue.sort()
        if seen != len(self.services):
            stuck = sorted(s for s, d in indegree.items() if d > 0)
            raise AssertionError(f"dependency graph is cyclic; {len(stuck)} nodes in cycles: {stuck}")

    def assert_edges_within_split(self) -> None:
        """No edge may cross a cohort boundary.

        X-World's rule, and the reason is the same: a train-cohort question about blast radius
        would otherwise drag a test service into its gold set, which is entity leakage wearing a
        graph traversal as a disguise. It matters more here than there, because traversal output
        *is* the gold answer for family 3 rather than one row of context.
        """
        for downstream, upstream, _crit in self.edges:
            ds, us = self.split_of(downstream), self.split_of(upstream)
            if ds != us:
                raise AssertionError(f"edge {downstream} -> {upstream} crosses {ds}/{us}")


def build_catalog(rng: Random) -> Catalog:
    """Construct the 60-service graph deterministically from `rng`.

    Threaded `rng`, never module-level `random` — same discipline as X-World's `seed.py`, and for
    the same reason: this feeds a hash that a year-old README claims to be comparable against.
    """
    services: dict[str, Service] = {}
    for t_idx, team in enumerate(TEAMS):
        # Alternate 24x7 and business rotations *within* each split, so both paging branches
        # exist in train, dev and test alike (X-World's rule, inherited for the same reason).
        hours = "24x7" if t_idx % 2 == 0 else "business"
        for suffix in SERVICE_SUFFIXES:
            sid = f"{team}-{suffix}"
            services[sid] = Service(
                service_id=sid,
                team=team,
                tier=SUFFIX_TIER[suffix],
                split=TEAM_SPLITS[team],
                rotation=f"{team}-primary",
                rotation_hours=hours,
                repo=f"github.com/acme/{sid}",
            )

    edges: list[tuple[str, str, str]] = []
    for team in TEAMS:
        for down_suffix, up_suffix, crit in INTRA_TEAM_EDGES:
            edges.append((f"{team}-{down_suffix}", f"{team}-{up_suffix}", crit))

    # Cross-team edges: an acyclic chain in cohort order, no wraparound. Team i's api depends on
    # team i+1's api within the same cohort, which gives every cohort a cross-team two-hop path
    # (team i api ⇢ team i+1 api ⇢ team i+1 cache) without closing a cycle.
    for split in SPLITS:
        cohort = [t for t in TEAMS if TEAM_SPLITS[t] == split]
        for a, b in pairwise(cohort):
            edges.append((f"{a}-api", f"{b}-api", "critical"))

    aliases = build_aliases(services)
    catalog = Catalog(services=services, edges=tuple(edges), aliases=aliases)
    catalog.assert_acyclic()
    catalog.assert_edges_within_split()
    # `rng` is accepted and deliberately unused for structure — the graph is fully determined by
    # the constants above. It stays in the signature because the corpus generator threads one rng
    # through every stage, and a stage that silently does not consume it is easier to reason
    # about than a stage that sometimes does.
    return catalog


def build_aliases(services: dict[str, Service]) -> dict[str, str]:
    """Alias table: every human-typed form of a service name, mapped to the canonical id.

    Exact by construction — the thread generator draws its abbreviations *from this table*, so
    entity linking is a dictionary match and nothing more. Do not reach for an NER model.

    The bare team name is deliberately NOT an alias: "payments" names five services, and a link
    that resolves it to one of them at random would put wrong entities in the cohort split and
    wrong services in family 3's traversal.
    """
    aliases: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}
    for sid in sorted(services):
        svc = services[sid]
        suffix = sid.split("-", 1)[1]
        forms = (
            sid,                                        # payments-api
            sid.replace("-", " "),                      # payments api
            f"svc-{sid}",                               # svc-payments-api
            f"{TEAM_ABBREV[svc.team]}-{suffix}",         # pay-api
            f"{TEAM_ABBREV[svc.team]}{suffix}",          # payapi
        )
        for form in forms:
            key = form.lower()
            collisions.setdefault(key, []).append(sid)
            aliases[key] = sid
    ambiguous = {k: v for k, v in collisions.items() if len(set(v)) > 1}
    if ambiguous:
        raise AssertionError(f"ambiguous aliases would mislink entities: {sorted(ambiguous)}")
    return aliases


# ── Traversal ─────────────────────────────────────────────────────────────────────────────────

def traverse(catalog: Catalog, service_id: str, *, hops: int, direction: str) -> set[str]:
    """Walk the dependency DAG from `service_id`, up to `hops` hops, excluding the start node.

    `direction` is "dependents" (who breaks if this goes down) or "dependencies" (what this needs
    to stay up). **Getting it backwards is pitfall 12 and it is the classic bug in this layer** —
    it produces multi-hop numbers that are plausible, wrong, and perfectly stable, so nothing
    downstream ever complains. `tests/test_graph.py` pins it against a hand-drawn three-node
    graph; that test exists because reading this function is not enough to be sure.

    Deviation from the docstring stub: the catalog is an explicit first argument rather than
    module state. A module-level default graph would make every traversal in the project depend
    on import-time global mutation, and the fixture in the test could not be isolated from it.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if service_id not in catalog.services:
        raise KeyError(service_id)

    step = catalog.dependents_of if direction == "dependents" else catalog.dependencies_of
    reached: set[str] = set()
    frontier = [service_id]
    for _ in range(hops):
        nxt: list[str] = []
        for node in frontier:
            for neighbour in step(node):
                if neighbour not in reached and neighbour != service_id:
                    reached.add(neighbour)
                    nxt.append(neighbour)
        if not nxt:
            break
        frontier = sorted(nxt)
    return reached


def tier_filtered(catalog: Catalog, service_ids: set[str], tier: int) -> set[str]:
    """The services in `service_ids` at exactly `tier`. Family 3's gold answer runs through here."""
    return {s for s in service_ids if catalog.tier_of(s) == tier}


# ── Entity linking ────────────────────────────────────────────────────────────────────────────
#
# A dictionary match plus an alias table. Not an NER model. The thread generator introduces the
# abbreviations, so the alias table is generated alongside them and is exact by construction.
#
# Still report linking precision/recall on a sample, so the number exists when someone asks.

LINKING_SAMPLE_SIZE = 100

# Characters that may abut an alias and still count as a match. A mention is only a mention at a
# token boundary: without this, "payapi" matches inside "payapiv2" and "pay-api" matches inside
# "pay-api-canary", inventing entities that the passage never named.
_BOUNDARY = set(" \t\n\r.,;:!?()[]{}\"'`/|<>*")


def link_entities(passage_text: str, catalog: Catalog, aliases: dict[str, str] | None = None) -> list[str]:
    """Resolve entity mentions in a passage against the service catalog.

    Longest alias first, so "payments-api" wins over any shorter form that is a prefix of it and
    a single mention never resolves to two services.
    """
    table = catalog.aliases if aliases is None else aliases
    haystack = passage_text.lower()
    found: set[str] = set()
    for alias in sorted(table, key=len, reverse=True):
        start = 0
        while True:
            at = haystack.find(alias, start)
            if at < 0:
                break
            before_ok = at == 0 or haystack[at - 1] in _BOUNDARY
            after = at + len(alias)
            after_ok = after == len(haystack) or haystack[after] in _BOUNDARY
            if before_ok and after_ok:
                found.add(table[alias])
                break
            start = at + 1
    return sorted(found)


def linking_prf(sample: dict[str, list[str]], hand_labels: dict[str, list[str]]) -> tuple[float, float, float]:
    """Micro-averaged precision / recall / F1 of `sample` against `hand_labels`.

    Micro rather than macro: passages carry wildly different mention counts, and macro-averaging
    lets a one-mention passage outvote a fifteen-mention thread.

    `hand_labels` is whatever you are grading against. Two callers exist and they are NOT the
    same claim, so keep them labelled apart in `results/`:
      - the generator's own mention record, which makes this a self-consistency check of the
        linker against the writer (worth having; not evidence the linker works on real prose);
      - a hand-checked sample of LINKING_SAMPLE_SIZE passages, which is the number to report.
    """
    tp = fp = fn = 0
    for passage_id in sorted(hand_labels):
        gold = set(hand_labels[passage_id])
        pred = set(sample.get(passage_id, ()))
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


# ── Traversal-augmented retrieval ─────────────────────────────────────────────────────────────
#
# The graph layer is a RESTRICTION on which passages the retriever may rank, not a retriever of
# its own. This half — question text to a set of passage ids — lives here, because it is pure
# graph and text and must stay importable without torch. The other half — rank that pool with
# the same encoder and fuse it with the flat run — lives in `retrieval/index.py`, because the
# `plus_graph` row has to come out of the same search path as every other row or the ablation is
# comparing harnesses instead of retrievers.

# ONE hop, frozen off the dev sweep (`make graph-sweep`, results/graph_sweep.csv), not chosen
# because two sounded deeper. Measured against the hybrid_rrf baseline, nDCG@10 on
# multi_hop_dependency — the family traversal exists for:
#
#     hops=0 (entity filter, no walk)  -0.003     hops=1  +0.012     hops=2  +0.004
#
# Two hops is WORSE than one, and the reason is visible in the pool: it takes the restriction from
# 6.2% of the corpus to 8.9% and 2.6 reached services to 4.3, so the second ring of neighbours
# dilutes the boost faster than it adds an answer. The corpus is built so that a two-hop answer
# genuinely differs from a one-hop one, and this component still cannot cash that in — which is
# the finding, not a reason to keep the deeper default.
DEFAULT_HOPS = 1

# Both directions, unioned, and that is a deliberate refusal to cheat. Family 3 asks its two
# variants in two fixed templates ("take X down ... which tier-1 services would be affected" vs
# "which services does X depend on"), so a direction classifier keyed on that wording would score
# beautifully here and be measuring the question generator. Nothing at query time tells you which
# way the asker means, so the honest default walks both and pays the precision. `dependents` and
# `dependencies` remain selectable, so the sweep can report what an oracle direction would have
# been worth — which is the headroom a real classifier could recover, stated as a number. On dev
# that headroom is small and it is worth stating rather than assuming: at one hop, multi_hop_
# dependency nDCG@10 moves +0.016 with an oracle `dependents` and +0.012 with `both`, so walking
# the wrong way half the time costs about 0.004. `dependencies` alone is -0.007 — worse than not
# traversing at all, which is what pitfall 12 looks like when you can see both rows at once.
BOTH_DIRECTIONS = "both"
TRAVERSAL_DIRECTIONS: tuple[str, ...] = (*DIRECTIONS, BOTH_DIRECTIONS)


@dataclass(frozen=True)
class Traversal:
    """What the graph layer decided for one question, kept as data so the caller can report it.

    `seeds` are the entities the question NAMED; `reached` is everything within `hops` of them,
    disjoint from `seeds`. `passage_ids` is the restricted pool: every passage linked to either.
    """

    seeds: tuple[str, ...]
    reached: tuple[str, ...]
    passage_ids: frozenset[str]

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(sorted({*self.seeds, *self.reached}))

    def __bool__(self) -> bool:
        return bool(self.passage_ids)


@dataclass(frozen=True)
class PassageIndex:
    """Everything the pool is built from, prepared once per index.

    Two facts, not one, and they are kept together because passing only the first is the mistake
    this class exists to make impossible — see `entity_agnostic`.
    """

    by_entity: dict[str, list[str]]
    # Passages that mention NO service at all. In this corpus that is the seven policy clauses,
    # 0.1% of 6,604 passages, and they belong in every pool: a clause about what the paging policy
    # requires is not about the wrong entity, it is about no entity, and it is equally relevant to
    # whichever one the question named.
    entity_agnostic: frozenset[str]


def build_passage_index(passage_entities: Mapping[str, Sequence[str]]) -> PassageIndex:
    """Prepare `{passage_id: entity_ids}` for querying. Built once per index, never per query."""
    return PassageIndex(
        by_entity=passages_by_entity(passage_entities),
        entity_agnostic=frozenset(pid for pid, ents in passage_entities.items() if not ents),
    )


def passages_by_entity(passage_entities: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Invert `{passage_id: entity_ids}` into `{entity_id: [passage_id, ...]}`.

    Built once per index, through `build_passage_index`, and read once per query:
    re-inverting eight thousand passages inside the query path would make the graph row's latency
    a property of this function rather than of retrieval.
    """
    inverted: dict[str, list[str]] = {}
    for passage_id in sorted(passage_entities):
        for entity_id in passage_entities[passage_id]:
            inverted.setdefault(entity_id, []).append(passage_id)
    return inverted


def traversal_augmented(
    catalog: Catalog,
    question_text: str,
    passage_index: PassageIndex,
    *,
    hops: int = DEFAULT_HOPS,
    direction: str = BOTH_DIRECTIONS,
    aliases: Mapping[str, str] | None = None,
) -> Traversal:
    """Resolve the question's entities, traverse the DAG, and return the passages linked to what
    was reached — for families 3 and 4, the multi-hop and temporal ones.

    THE SEEDS COME OUT OF THE QUESTION TEXT, AND NOWHERE ELSE
    --------------------------------------------------------
    `Question.entity_ids` is right there and using it would be reading the answer key. Family 3
    sets it to `sorted({sid, *reached})` — the traversal result — precisely so the cohort router
    cannot strand a gold service in another split, which means the field CONTAINS THE GOLD ANSWER
    for `upstream_chain`. A graph layer seeded from it would score near-perfectly on the family it
    was built for, be impossible to distinguish from a working one, and be worth nothing on a real
    question. `hops` is a config for the same reason: `Question.hops` is a generator-side label.
    So the only input from the question is its prose, linked by the same `link_entities` the
    corpus uses on passages.

    THE SEED IS IN THE POOL, AND THAT IS WHERE FAMILY 4'S WIN COMES FROM
    -------------------------------------------------------------------
    Traversal is the interesting half, but it is not the useful half for family 4. That family
    names one service and asks which changes landed in a date window; the distractors are the
    near-identical changelog entries of every OTHER service, which is exactly what cosine
    similarity cannot separate. Restricting to passages that mention the named service is a
    structured filter, and it is the whole mechanism. Dropping the seed to "only report what the
    graph added" would delete it.

    WHAT THIS DOES NOT DO — AND THE DEVIATION FROM THE STUB SIGNATURE
    ----------------------------------------------------------------
    It does not retrieve, and it does not union. The stub took `flat_results` and returned an
    augmented list, which would have made the graph row's ordering come from a filter over
    whatever the flat run happened to surface in its top-k — so a two-hop service card sitting at
    flat rank 800 could never be recovered, and the one thing the graph is for is recovering
    exactly that. Returning the pool instead lets the caller RE-RETRIEVE inside it with the same
    components and fuse the two runs by the same RRF. See `retrieval/index.py`.

    ENTITY-AGNOSTIC PASSAGES ARE IN EVERY POOL, AND LEAVING THEM OUT COST REAL nDCG
    -------------------------------------------------------------------------------
    The first version of this restricted to the traversed entities and nothing else, which sounds
    like the same thing and is not. Measured on dev: 19% of family 3's gold passages were
    unreachable by any entity restriction, because a `blast_radius` question's gold set includes
    the paging-policy clause that says tier-1 dependents get paged — and a policy clause names no
    service. The restricted run is half of the fusion, so it was voting hard for entity-mentioning
    noise against a passage it structurally could not see, and `multi_hop_dependency` nDCG@10 fell
    0.034 BELOW the flat baseline. The family the graph layer exists for was the one it hurt.

    The fix is not a weight. A pool meant to exclude passages about OTHER services should never
    have excluded passages about no service; that was a category error, not a tuning parameter.
    It costs nothing in filter strength — those passages are 0.1% of this corpus.

    An empty return is the correct answer for a question that names no service — policy questions,
    family 8's nonexistent-entity mode — and the caller must treat it as a no-op rather than as an
    empty candidate list, or the graph config would return nothing on those questions. Note that
    "no seeds" therefore means an empty pool, NOT a pool of the entity-agnostic passages alone:
    with nothing traversed there is no restriction to apply, and narrowing the whole corpus to
    seven policy clauses would be the most destructive possible reading of a no-op.
    """
    if direction not in TRAVERSAL_DIRECTIONS:
        raise ValueError(f"direction must be one of {TRAVERSAL_DIRECTIONS}, got {direction!r}")
    if hops < 0:
        raise ValueError(f"hops must be >= 0, got {hops}")

    table = catalog.aliases if aliases is None else aliases
    seeds = link_entities(question_text, catalog, table)
    directions = DIRECTIONS if direction == BOTH_DIRECTIONS else (direction,)

    reached: set[str] = set()
    for seed in seeds:
        for one_way in directions:
            reached |= traverse(catalog, seed, hops=hops, direction=one_way)
    reached -= set(seeds)

    if not seeds:
        return Traversal((), (), frozenset())

    passage_ids = frozenset(
        passage_id
        for entity_id in (*seeds, *reached)
        for passage_id in passage_index.by_entity.get(entity_id, ())
    ) | passage_index.entity_agnostic
    return Traversal(tuple(seeds), tuple(sorted(reached)), passage_ids)
