"""The eight question families, their gold labels, and the entity-disjoint cohort split.

Six of the eight are programmatically checkable because their answers are entity sets, IDs or
dates — not prose. That is deliberate and it is the rhyme with X-World's verifier: it keeps the
LLM judge out of the headline number. Only family 7's prose summary needs a judge, and it is
reported in its own flagged column, never folded into the average (pitfall 11).

Questions are generated FROM facts, so `gold_facts` is assigned by construction. The gold
passage set is derived from it at eval time via `Corpus.relevant_passages` — never stored here.

WHAT THIS FILE READS
--------------------
The fact table and the catalog, and nothing else. Not `meta.json`, not the procedure list the
generator happened to return, not the passage text. Two reasons:

  - A question generated from rendered text would be a question about whatever the templates
    said, and the label would be an annotation of that text. Generating from facts is what makes
    the gold set a property of the generator rather than of a reading of its output.
  - The fact table is what survives a regeneration. Anything derived from generator internals is
    a second source of truth waiting to disagree with the first.

`gold_facts` are fact ids; `gold_answer` is the checkable answer (an id set, a value, a boolean);
neither is ever a passage id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise
from random import Random
from typing import Any, Literal

from . import graph

Family = Literal[
    "procedure_lookup",
    "near_duplicate",
    "multi_hop_dependency",
    "temporal_change",
    "causal_recall",
    "policy_constraint",
    "synthesis",
    "unanswerable",
]

ALL_FAMILIES: tuple[Family, ...] = (
    "procedure_lookup",       # "how do we drain a node in the payments cluster?"   kills: nothing (baseline)
    "near_duplicate",         # same procedure for 4 services; one is correct       kills: naive dense
    "multi_hop_dependency",   # "take auth-cache down — which tier-1 services page?" kills: flat retrieval
    "temporal_change",        # "what changed on checkout between Feb 3 and Feb 10?" kills: pure vector search
    "causal_recall",          # "have we seen this stack trace before?"             kills: keyword-only
    "policy_constraint",      # "can we deploy billing during the freeze?"          kills: single-doc retrieval
    "synthesis",              # "every Q1 db-primary action item, and which are open" kills: shallow k
    "unanswerable",           # a fact the corpus genuinely does not contain        kills: everything
)

# Answer type per family — this is what eval/run_eval.py switches on for end-to-end scoring.
ANSWER_TYPE: dict[Family, str] = {
    "procedure_lookup":     "passage_set",
    "near_duplicate":       "passage_set",
    "multi_hop_dependency": "service_id_set",
    "temporal_change":      "change_id_set",
    "causal_recall":        "incident_id_set",
    "policy_constraint":    "boolean_with_citations",
    "synthesis":            "item_set_with_status",   # + a judged prose column, flagged separately
    "unanswerable":         "abstain",
}

# Family 8 is generated two ways and REPORTED SEPARATELY, because the second is easy and the
# first is not. Collapsing them into one abstention number hides the only hard half.
UNANSWERABLE_MODES = ("plausible_but_absent", "nonexistent_entity")

# How many questions to generate per family, per cohort. Capped rather than exhaustive: every
# runbook doc could yield a procedure_lookup question, which would make family 1 four times the
# size of family 6 and turn any average over families into an average over runbooks.
#
# The cohorts are NOT equally sized (train has 7 teams, dev 3, test 2), so the caps are scaled.
# A per-family cap that the cohort cannot fill is reported by `generate`, not silently accepted:
# a family with three questions in test is not a measurable family, and finding that out from a
# log line is much cheaper than finding it out from a suspiciously round nDCG.
TARGET_PER_FAMILY = {"train": 90, "dev": 40, "test": 40}

# Minimum any family must reach in any cohort before the generated set is usable. Below this the
# per-family numbers are noise and the ablation table cannot be read.
MIN_PER_FAMILY_PER_SPLIT = 12

# --------------------------------------------------------------------------------------
# Question phrasings. Deliberately NOT paraphrased into the runbook's own wording: a question
# that reuses the passage's vocabulary is a lexical-overlap test, which BM25 wins by definition
# and which tells you nothing about the dense retriever you are about to spend a week training.
# --------------------------------------------------------------------------------------

PROCEDURE_PHRASE = {
    "drain-queue":         "work off a queue backlog",
    "rotate-credentials":  "rotate an expiring credential",
    "failover-primary":    "fail over to the replica",
    "clear-cache":         "get rid of stale cached entries",
    "rebuild-index":       "rebuild the search index",
    "scale-out":           "add capacity under load",
    "restart-pods":        "cycle every replica safely",
    "rollback-release":    "undo a bad release",
    "replay-dlq":          "reprocess messages that failed",
    "expand-disk":         "get more disk space",
    "rotate-certificates": "replace TLS certificates before they expire",
    "throttle-ingress":    "shed incoming traffic",
}

# Policy clauses each family must cite. Hard-coded by number and verified in `generate` against
# the fact table, because a policy edit that renumbers a clause would otherwise silently move
# every family-3 and family-6 gold set onto the wrong text.
PAGING_TIER1_CLAUSE = "policy:change_management:4"   # tier-1 rollback pages every downstream dependent
FREEZE_EXCEPTION_CLAUSE = "policy:change_management:2"  # freeze + approved exception ticket


@dataclass
class Question:
    question_id: str
    family: Family
    text: str
    gold_facts: list[str]          # -> Corpus.relevant_passages() expands these at eval time
    gold_answer: Any               # entity ids / change ids / bool / None for unanswerable
    entity_ids: list[str] = field(default_factory=list)   # drives the cohort split
    mode: str | None = None        # set for family 8
    hops: int = 1                  # traversal depth for families 3/4
    # The cohort a question belongs to when it names no real entity. Only family 8's
    # `nonexistent_entity` mode needs it: the question mentions a team's naming convention but no
    # service that exists, so there is nothing for the entity router to route on — and without
    # this the mode would land in one arbitrary cohort and strand the family in the others.
    cohort_hint: str | None = None

    @property
    def answer_type(self) -> str:
        return ANSWER_TYPE[self.family]


def generate(corpus, seed: int) -> list[Question]:
    """Generate questions from the fact table. Never from the passage text."""
    rng = Random(seed)
    facts = corpus.facts

    for clause in (PAGING_TIER1_CLAUSE, FREEZE_EXCEPTION_CLAUSE):
        if clause not in facts:
            raise AssertionError(
                f"{clause} is missing from the fact table — a policy document was edited or "
                "renumbered, and families 3 and 6 would cite the wrong clause"
            )

    index = _FactIndex(corpus)
    questions: list[Question] = []
    for split in graph.SPLITS:
        target = TARGET_PER_FAMILY[split]
        questions += _procedure_lookup(rng, corpus, index, split, target)
        questions += _near_duplicate(rng, corpus, index, split, target)
        questions += _multi_hop(rng, corpus, index, split, target)
        questions += _temporal_change(rng, corpus, index, split, target)
        questions += _causal_recall(rng, corpus, index, split, target)
        questions += _policy_constraint(rng, corpus, index, split, target)
        questions += _synthesis(rng, corpus, index, split, target)
        questions += _unanswerable(rng, corpus, index, split, target)

    _assert_question_invariants(corpus, questions)
    return questions


# --------------------------------------------------------------------------------------
# Fact-table views. Built once; every family reads from these rather than re-scanning.
# --------------------------------------------------------------------------------------

class _FactIndex:
    def __init__(self, corpus):
        self.corpus = corpus
        cat = corpus.catalog
        self.by_kind: dict[str, list] = {}
        for fact in corpus.facts.values():
            self.by_kind.setdefault(fact.kind, []).append(fact)
        for kind in self.by_kind:
            self.by_kind[kind].sort(key=lambda f: f.fact_id)

        # Procedure groups: the near-duplicate siblings, keyed by `procedure_key`.
        #
        # NOT keyed on (slug, variant). There are more procedures than (archetype, variant)
        # combinations, so that pair repeats — and keying on it merged two procedures from
        # different cohorts into one group whose "siblings" were unrelated documents in the wrong
        # split. The key carries the procedure's ordinal for exactly that reason.
        self.procedure_groups: dict[str, list] = {}
        self.slug_of: dict[str, str] = {}
        for fact in self.by_kind.get("procedure", ()):
            key = fact.value["procedure_key"]
            self.procedure_groups.setdefault(key, []).append(fact)
            self.slug_of[key] = fact.value["slug"]
        for key in self.procedure_groups:
            self.procedure_groups[key].sort(key=lambda f: f.subject)

        self.threshold_by_proc: dict[tuple[str, str], Any] = {
            (_proc_key(f.fact_id), f.subject): f for f in self.by_kind.get("threshold", ())
        }
        self.escalation_by_proc: dict[tuple[str, str], Any] = {
            (_proc_key(f.fact_id), f.subject): f
            for f in self.by_kind.get("escalation_target", ())
        }

        self.incidents_by_service: dict[str, list] = {}
        for fact in self.by_kind.get("root_cause", ()):
            self.incidents_by_service.setdefault(fact.subject, []).append(fact)
        for sid in self.incidents_by_service:
            self.incidents_by_service[sid].sort(key=lambda f: (f.valid_from, f.fact_id))

        self.changes_by_service: dict[str, list] = {}
        for fact in self.by_kind.get("change", ()):
            self.changes_by_service.setdefault(fact.subject, []).append(fact)
        for sid in self.changes_by_service:
            self.changes_by_service[sid].sort(key=lambda f: (f.valid_from, f.fact_id))

        self.action_items_by_service: dict[str, list] = {}
        for fact in self.by_kind.get("action_item", ()):
            self.action_items_by_service.setdefault(fact.subject, []).append(fact)
        for sid in self.action_items_by_service:
            self.action_items_by_service[sid].sort(key=lambda f: (f.valid_from, f.fact_id))

        # Which procedures exist for each service — family 8's plausible-but-absent mode is built
        # from the complement of this.
        self.procs_by_service: dict[str, set[str]] = {}
        for fact in self.by_kind.get("procedure", ()):
            self.procs_by_service.setdefault(fact.subject, set()).add(
                fact.value["procedure_key"]
            )
        self.procs_by_split: dict[str, list[str]] = {}
        for key, members in self.procedure_groups.items():
            split = cat.split_of(members[0].subject)
            self.procs_by_split.setdefault(split, []).append(key)
        for split in self.procs_by_split:
            self.procs_by_split[split].sort()


def _proc_key(fact_id: str) -> str:
    """`threshold:p007-drain-queue-primary:payments-worker` -> `p007-drain-queue-primary`."""
    return fact_id.split(":")[1]


def _qid(family: str, n: int) -> str:
    return f"q-{family}-{n:04d}"


def _take(rng: Random, items: list, n: int) -> list:
    """Deterministic sample of up to `n`, order-stable."""
    if len(items) <= n:
        return list(items)
    return sorted(rng.sample(items, n), key=lambda x: repr(x))


# --------------------------------------------------------------------------------------
# Family 1 — procedure_lookup. The baseline: nothing is supposed to fail here.
# --------------------------------------------------------------------------------------

def _procedure_lookup(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    candidates = [
        f for f in index.by_kind.get("procedure", ())
        if cat.split_of(f.subject) == split
    ]
    out = []
    for i, fact in enumerate(_take(rng, candidates, target)):
        slug = fact.value["slug"]
        sid = fact.subject
        out.append(Question(
            question_id=_qid("proc", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="procedure_lookup",
            text=f"What is the documented procedure to {PROCEDURE_PHRASE[slug]} on {sid}?",
            gold_facts=[fact.fact_id],
            gold_answer=None,           # the answer IS the passage set
            entity_ids=[sid],
        ))
    return out


# --------------------------------------------------------------------------------------
# Family 2 — near_duplicate. The one that kills naive dense retrieval.
#
# Every question here has 2-4 near-identical sibling documents in the corpus, differing only in
# the value being asked for. `gold_facts` is the ONE sibling's fact, so a retriever that returns
# the wrong sibling scores zero even though the passage it returned is 95% the same text.
# --------------------------------------------------------------------------------------

def _near_duplicate(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    pairs: list[tuple[str, Any, str]] = []
    for key, members in sorted(index.procedure_groups.items()):
        if cat.split_of(members[0].subject) != split or len(members) < 3:
            continue
        slug = index.slug_of[key]
        for member in members:
            sid = member.subject
            t = index.threshold_by_proc.get((key, sid))
            e = index.escalation_by_proc.get((key, sid))
            if t:
                pairs.append(("threshold", t, slug))
            if e:
                pairs.append(("escalation", e, slug))

    out = []
    for kind, fact, slug in _take(rng, pairs, target):
        sid = fact.subject
        if kind == "threshold":
            text = (
                f"Several services have a near-identical runbook for how to "
                f"{PROCEDURE_PHRASE[slug]}. For {sid} specifically, what number does that "
                f"procedure page at?"
            )
            answer = fact.value
        else:
            text = (
                f"The runbook for how to {PROCEDURE_PHRASE[slug]} exists for several services "
                f"with the same wording. Which rotation does the {sid} one tell you to escalate to?"
            )
            answer = fact.value
        out.append(Question(
            question_id=_qid("dup", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="near_duplicate",
            text=text,
            gold_facts=[fact.fact_id],
            gold_answer=answer,
            entity_ids=[sid],
        ))
    return out


# --------------------------------------------------------------------------------------
# Family 3 — multi_hop_dependency. The one that kills flat retrieval.
#
# The answer requires: the dependency edges (services store, one card per service), the tier of
# each service reached (a DIFFERENT card), and the policy clause that says tier-1 dependents are
# paged (a third store). No single passage contains the answer, and no amount of k fixes that —
# which is the whole argument for the graph layer in Part 4.
# --------------------------------------------------------------------------------------

def _multi_hop(rng, corpus, index, split, target) -> list[Question]:
    """Two variants, one per traversal direction.

    Both directions are generated on purpose. `blast_radius` walks *dependents* (who breaks if
    this goes down); `upstream_chain` walks *dependencies* (what this needs to stay up). They are
    the two halves of pitfall 12, and a system that has them backwards answers both variants with
    the other one's answer — plausible, stable, and wrong. Having both in the eval set means the
    error shows up as two symmetric family-3 failures rather than as a mediocre average.
    """
    cat = corpus.catalog
    candidates = []
    for sid in cat.ids(split=split):
        two_down = graph.traverse(cat, sid, hops=2, direction="dependents")
        one_down = graph.traverse(cat, sid, hops=1, direction="dependents")
        tier1_two = graph.tier_filtered(cat, two_down, 1)
        tier1_one = graph.tier_filtered(cat, one_down, 1)
        if tier1_two:
            # Prefer services where the two-hop answer differs from the one-hop answer: those are
            # the questions a flat retriever cannot get right by finding one card. Ones where they
            # agree are kept as easier instances, marked hops=1.
            candidates.append(
                ("blast_radius", sid, two_down, tier1_two, 2 if tier1_two != tier1_one else 1)
            )

        two_up = graph.traverse(cat, sid, hops=2, direction="dependencies")
        one_up = graph.traverse(cat, sid, hops=1, direction="dependencies")
        if two_up:
            candidates.append(
                ("upstream_chain", sid, two_up, two_up, 2 if two_up != one_up else 1)
            )

    out = []
    for variant, sid, reached, answer, hops in _take(rng, candidates, target):
        # The dependency edges inside the traversed subgraph. Every one of them is a separate
        # passage (one service card each), which is what makes this family unanswerable from a
        # single retrieval no matter how large k gets.
        gold_facts = []
        for downstream in sorted({sid, *reached}):
            for upstream in cat.dependencies_of(downstream):
                if upstream == sid or upstream in reached:
                    fid = f"dependency:{downstream}->{upstream}"
                    if fid in corpus.facts:
                        gold_facts.append(fid)

        if variant == "blast_radius":
            # The tier of each answer lives on a different card from the edge that reached it, and
            # the clause that says tier-1 dependents get paged lives in a third store.
            gold_facts.append(PAGING_TIER1_CLAUSE)
            gold_facts += [f"tier:{t}" for t in sorted(answer)]
            text = (
                f"We need to take {sid} down for maintenance. Which tier-1 services would be "
                f"affected and have their on-call paged?"
            )
        else:
            text = (
                f"{sid} is degraded and we suspect something it relies on. Which services does "
                f"{sid} depend on, directly or indirectly?"
            )

        out.append(Question(
            question_id=_qid("hop", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="multi_hop_dependency",
            text=text,
            gold_facts=sorted(set(gold_facts)),
            gold_answer=sorted(answer),
            # Every traversed service is an entity of this question. Listing only `sid` would let
            # the cohort router put the source in train and a service in its own gold answer in
            # test — entity leakage wearing a graph traversal as a disguise.
            entity_ids=sorted({sid, *reached}),
            hops=hops,
        ))
    return out


# --------------------------------------------------------------------------------------
# Family 4 — temporal_change. The one that kills pure vector search.
#
# Two dates and a service. There is no embedding of "between the 3rd and the 10th" that ranks the
# right changelog entries above the wrong ones — the entries are near-identical in wording and
# differ only in a timestamp, which is exactly what cosine similarity throws away.
# --------------------------------------------------------------------------------------

def _temporal_change(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    candidates = []
    for sid in cat.ids(split=split):
        incidents = index.incidents_by_service.get(sid, [])
        changes = index.changes_by_service.get(sid, [])
        if len(incidents) < 2 or not changes:
            continue
        dates = sorted({inc.valid_from for inc in incidents})
        for a, b in pairwise(dates):
            window = [c for c in changes if a < c.valid_from <= b]
            # A window with nothing in it is not a temporal question, and a window with twenty
            # entries is a synthesis question wearing a date range. 1-8 keeps the answer a set
            # that fits inside k=20 alongside the distractors.
            if 1 <= len(window) <= 8:
                candidates.append((sid, a, b, window))

    out = []
    for sid, a, b, window in _take(rng, candidates, target):
        out.append(Question(
            question_id=_qid("time", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="temporal_change",
            text=(
                f"Between the {_pretty(a)} and the {_pretty(b)} incidents on {sid}, what changed "
                f"on that service? List the change IDs."
            ),
            gold_facts=sorted(c.fact_id for c in window),
            gold_answer=sorted(c.value["change_id"] for c in window),
            entity_ids=[sid],
        ))
    return out


def _pretty(iso: str) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    months = ("January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December")
    return f"{d} {months[m - 1]} {y}"


# --------------------------------------------------------------------------------------
# Family 5 — causal_recall. The one that kills keyword-only retrieval.
#
# The question quotes a stack trace; the answer is every prior incident with that signature. The
# signature appears verbatim in the postmortems, so BM25 does well on the summary sections — but
# the same signature is discussed in threads in completely different words ("that pool thing
# again"), and those are the ones only a dense retriever finds.
# --------------------------------------------------------------------------------------

def _causal_recall(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    candidates = []
    for sid in cat.ids(split=split):
        by_sig: dict[str, list] = {}
        for fact in index.incidents_by_service.get(sid, []):
            by_sig.setdefault(fact.value["signature"], []).append(fact)
        for sig, members in sorted(by_sig.items()):
            if len(members) >= 2:
                candidates.append((sid, sig, members))

    out = []
    for sid, sig, members in _take(rng, candidates, target):
        out.append(Question(
            question_id=_qid("cause", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="causal_recall",
            text=(
                f"{sid} is throwing {sig} again. Have we hit this before on this service, and "
                f"which incidents were they?"
            ),
            gold_facts=sorted(f.fact_id for f in members),
            gold_answer=sorted(f.value["incident_id"] for f in members),
            entity_ids=[sid],
        ))
    return out


# --------------------------------------------------------------------------------------
# Family 6 — policy_constraint. The one that kills single-document retrieval.
#
# Answering needs the freeze notice (does a freeze cover this service, and is there an approved
# exception?) AND the change-management clause (what does an approved exception permit?). Retrieve
# one and you answer confidently and wrongly in one of the two directions.
# --------------------------------------------------------------------------------------

def _policy_constraint(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    freezes = [
        f for f in index.by_kind.get("freeze", ())
        if cat.split_of(f.value["services"][0]) == split
    ]
    candidates = []
    for freeze in freezes:
        # The deploy is permitted unless an ACTIVE freeze covers the service with no approved
        # exception. An expired freeze permits regardless of its ticket — which is why the answer
        # cannot be read off the presence of an "EXC-" string in the retrieved passage.
        active = freeze.value["state"] == "active"
        allowed = (not active) or freeze.value["exception_ticket"] is not None
        for sid in freeze.value["services"]:
            candidates.append((sid, freeze, allowed))

    out = []
    for sid, freeze, allowed in _take(rng, candidates, target):
        out.append(Question(
            question_id=_qid("policy", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="policy_constraint",
            text=(
                f"Can we ship a deploy to {sid} today? Someone mentioned a "
                f"{freeze.value['reason']} freeze on that team."
            ),
            gold_facts=sorted({freeze.fact_id, FREEZE_EXCEPTION_CLAUSE}),
            gold_answer=allowed,
            entity_ids=sorted(freeze.value["services"]),
        ))
    return out


# --------------------------------------------------------------------------------------
# Family 7 — synthesis. The one that kills shallow k.
#
# The gold set is every action-item section across a quarter of incidents on one service — often
# five or six passages. A retriever that stops at k=5 cannot win this family no matter how good
# its ranking is, which is why `duplication_stats` reports gold-set size per family and why
# recall@20 is the headline k rather than recall@5.
# --------------------------------------------------------------------------------------

QUARTER_DAYS = 90

def _synthesis(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    frozen = date.fromisoformat(corpus.frozen_now)
    windows = []
    for q in range(1, 6):
        end = frozen - timedelta(days=QUARTER_DAYS * (q - 1))
        start = frozen - timedelta(days=QUARTER_DAYS * q)
        windows.append((start.isoformat(), end.isoformat()))

    candidates = []
    for sid in cat.ids(split=split):
        items = index.action_items_by_service.get(sid, [])
        for start, end in windows:
            inside = [i for i in items if start <= i.valid_from < end]
            if len(inside) >= 2:
                candidates.append((sid, start, end, inside))

    out = []
    for sid, start, end, inside in _take(rng, candidates, target):
        out.append(Question(
            question_id=_qid("synth", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="synthesis",
            text=(
                f"List every action item raised by {sid} incidents between {_pretty(start)} and "
                f"{_pretty(end)}, and say which of them are still open."
            ),
            gold_facts=sorted(i.fact_id for i in inside),
            gold_answer={
                i.value["action_item_id"]: i.value["status"]
                for i in sorted(inside, key=lambda f: f.value["action_item_id"])
            },
            entity_ids=[sid],
        ))
    return out


# --------------------------------------------------------------------------------------
# Family 8 — unanswerable. The one every RAG demo fails.
#
# Two modes, REPORTED SEPARATELY, because the second is easy and the first is not:
#
#   nonexistent_entity   — names a service that does not exist. A retriever returns low-scoring
#                          junk and any sane threshold abstains. Nearly free.
#   plausible_but_absent — names a REAL service and a REAL procedure that was never written for
#                          that service. Retrieval returns the sibling runbooks for other
#                          services with high confidence, every one of them near-identical to
#                          what an answer would look like. This is the mode that separates a
#                          system that knows what its corpus contains from one that pattern-matches.
#
# `gold_facts` is empty, so `relevant_passages` returns the empty set. That is correct and it is
# what the abstention metric keys on; a family-8 question with a non-empty gold set is a bug.
# --------------------------------------------------------------------------------------

FAKE_SUFFIXES = ("relay", "shim", "collector", "reaper", "broker", "proxy")


def _unanswerable(rng, corpus, index, split, target) -> list[Question]:
    cat = corpus.catalog
    teams = sorted({cat.services[s].team for s in cat.ids(split=split)})
    out: list[Question] = []
    half = max(1, target // 2)

    # Mode A — plausible but absent: real service, real procedure, never written for it.
    absent = []
    for sid in cat.ids(split=split):
        have = index.procs_by_service.get(sid, set())
        for key in index.procs_by_split.get(split, []):
            if key not in have:
                absent.append((sid, key))
    for sid, key in _take(rng, absent, half):
        slug = index.slug_of[key]
        out.append(Question(
            question_id=_qid("unans", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="unanswerable",
            text=(
                f"What number does the runbook for how to {PROCEDURE_PHRASE[slug]} on {sid} "
                f"page at?"
            ),
            gold_facts=[],
            gold_answer=None,
            entity_ids=[sid],
            mode="plausible_but_absent",
        ))

    # Mode B — nonexistent entity: a name that follows the fleet's convention and is not in it.
    fake_pool = [
        f"{team}-{suffix}" for team in teams for suffix in FAKE_SUFFIXES
        if f"{team}-{suffix}" not in cat.services
    ]
    templates = (
        "Which team owns {fake}, and what tier is it?",
        "What is the escalation path for {fake} out of hours?",
        "Which services depend on {fake}?",
        "What was the root cause of the last {fake} incident?",
    )
    for i, fake in enumerate(_take(rng, fake_pool, target - len(out))):
        out.append(Question(
            question_id=_qid("unans", len(out) + 1 + _SPLIT_OFFSET[split]),
            family="unanswerable",
            text=templates[i % len(templates)].format(fake=fake),
            gold_facts=[],
            gold_answer=None,
            entity_ids=[],              # names nothing real — hence cohort_hint
            mode="nonexistent_entity",
            cohort_hint=split,
        ))
    return out


# Question ids must be unique across cohorts, and the cohort is not part of the id (a question
# should not carry its split in its name — that is what makes it trivially possible to train on
# the wrong one). Offsets keep them disjoint without encoding the split.
_SPLIT_OFFSET = {"train": 0, "dev": 3000, "test": 6000}


# --------------------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------------------

def _assert_question_invariants(corpus, questions: list[Question]) -> None:
    """Properties that must hold before a single retrieval number is computed.

    Run inside `generate` for the same reason the corpus invariants are: a question set that
    violates one of these still produces a complete, plausible ablation table.
    """
    ids = [q.question_id for q in questions]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate question ids")

    for q in questions:
        # Every gold fact must exist, or the gold set silently shrinks.
        missing = [f for f in q.gold_facts if f not in corpus.facts]
        if missing:
            raise AssertionError(f"{q.question_id} cites unknown facts {missing}")

        if q.family == "unanswerable":
            if q.gold_facts:
                raise AssertionError(f"{q.question_id} is unanswerable but has gold facts")
            if corpus.relevant_passages(q):
                raise AssertionError(f"{q.question_id} is unanswerable but has gold passages")
            if q.mode not in UNANSWERABLE_MODES:
                raise AssertionError(f"{q.question_id} has mode {q.mode!r}")
        else:
            # An answerable question with an empty gold passage set is unwinnable, and it drags
            # its family's recall toward zero in a way that reads exactly like a bad retriever.
            if not corpus.relevant_passages(q):
                raise AssertionError(
                    f"{q.question_id} ({q.family}) has no gold passages — its facts "
                    f"{q.gold_facts} have no provenance under the active chunking"
                )
            if not q.entity_ids:
                raise AssertionError(f"{q.question_id} is answerable but names no entity")

        # A question must not span cohorts. This is asserted here, on the question, rather than
        # only on the split — by the time `split_by_entity_cohort` runs, a question whose entities
        # straddle two cohorts has no correct home and would be assigned to one arbitrarily.
        splits = {corpus.catalog.split_of(e) for e in q.entity_ids
                  if e in corpus.catalog.services}
        if len(splits) > 1:
            raise AssertionError(f"{q.question_id} spans cohorts {sorted(splits)}")

    # Every family must be usable in every cohort. A cohort split can strand a family, and a
    # family with three questions in test is not a measurable family.
    counts = family_counts(corpus, questions)
    thin = {
        (split, family): n
        for split, per_family in sorted(counts.items())
        for family, n in sorted(per_family.items())
        if n < MIN_PER_FAMILY_PER_SPLIT
    }
    if thin:
        raise AssertionError(
            f"families below MIN_PER_FAMILY_PER_SPLIT={MIN_PER_FAMILY_PER_SPLIT}: {thin}"
        )


def family_counts(corpus, questions: list[Question]) -> dict[str, dict[str, int]]:
    """`{split: {family: n}}`, using the same cohort rule the split will use."""
    out: dict[str, dict[str, int]] = {s: {f: 0 for f in ALL_FAMILIES} for s in graph.SPLITS}
    for q in questions:
        split = cohort_of(corpus, q)
        out[split][q.family] += 1
    return out


def cohort_of(corpus, question: Question) -> str:
    """The cohort a question belongs to: its entities' split, or `cohort_hint` if it names none."""
    splits = sorted({
        corpus.catalog.split_of(e) for e in question.entity_ids
        if e in corpus.catalog.services
    })
    if len(splits) == 1:
        return splits[0]
    if not splits and question.cohort_hint:
        return question.cohort_hint
    raise AssertionError(
        f"{question.question_id} has no single cohort (entities in {splits}, "
        f"hint {question.cohort_hint!r})"
    )


# --------------------------------------------------------------------------------------
# Splits — entity-disjoint, not seed-disjoint (Part 3).
#
# A different generation seed is not a different corpus if the same service names appear. A
# fine-tuned embedding model memorizes entity names ferociously, and this is the single easiest
# way to report a fake 20-point gain. Partition ENTITIES into cohorts, then assign questions by
# the entities they touch — and assert it in a test.
#
# A cohort split can also strand a family entirely (e.g. every quarter-end-freeze policy
# question lands in train); the test asserts all 8 families survive in each split.
# --------------------------------------------------------------------------------------

SPLIT_RATIOS = {"train": 0.7, "dev": 0.15, "test": 0.15}


def split_by_entity_cohort(questions: list[Question], seed: int = 0) -> dict[str, list[Question]]:
    """Partition entities into train/dev/test cohorts, then route questions by entity.

    The cohort boundary is not drawn here and is not drawn from `seed`: it is `graph.TEAM_SPLITS`,
    inherited from X-World so the Part 10 bridge is not contaminated (see graph.py's module
    docstring). `seed` is accepted and ignored for exactly that reason — a resampled partition
    would silently break the bridge alignment and every entity-disjointness claim made against an
    earlier run. Nothing in this function is random.

    Routing reads the team off the entity id rather than the catalog, because a service id IS
    `{team}-{suffix}` by construction (graph.SERVICE_SUFFIXES) and this keeps the split usable on
    a question list alone — the disjointness test takes no corpus. `test_split_routing_agrees_with_
    the_catalog` pins the two derivations against each other so the shortcut cannot drift.
    """
    del seed  # see docstring: the partition is inherited, never sampled
    out: dict[str, list[Question]] = {s: [] for s in graph.SPLITS}
    for q in questions:
        out[_cohort_from_ids(q)].append(q)

    for split, rows in out.items():
        missing = set(ALL_FAMILIES) - families_present(rows)
        if missing:
            raise AssertionError(
                f"the {split} cohort has no questions for {sorted(missing)} — a cohort split can "
                "strand a family entirely, and a family missing from test cannot be reported on"
            )
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        shared = entities_in(out[a]) & entities_in(out[b])
        if shared:
            raise AssertionError(f"{a}/{b} share entities: {sorted(shared)[:5]}")
    return out


def _cohort_from_ids(q: Question) -> str:
    """The cohort of a question, from its entity ids alone."""
    splits = sorted({
        graph.TEAM_SPLITS[e.split("-", 1)[0]]
        for e in q.entity_ids
        if e.split("-", 1)[0] in graph.TEAM_SPLITS
    })
    if len(splits) == 1:
        return splits[0]
    if not splits and q.cohort_hint:
        # Family 8's `nonexistent_entity` mode names no service that exists, so there is nothing
        # to route on and the hint is the only cohort signal.
        return q.cohort_hint
    raise AssertionError(
        f"{q.question_id} has no single cohort (entities {q.entity_ids} -> {splits}, "
        f"hint {q.cohort_hint!r})"
    )


def observed_ratios(splits: dict[str, list[Question]]) -> dict[str, float]:
    """Share of questions per split, for reporting next to SPLIT_RATIOS.

    They will not match exactly and are not meant to: the ratio is a property of how many services
    each team owns and how many questions each family could build from them, not a sampling target.
    Reporting both is how the gap stays visible instead of being assumed away.
    """
    total = sum(len(v) for v in splits.values()) or 1
    return {s: len(v) / total for s, v in splits.items()}


def entities_in(questions: list[Question]) -> set[str]:
    """Union of entity ids touched. Used by the disjointness test."""
    return {e for q in questions for e in q.entity_ids}


def families_present(questions: list[Question]) -> set[Family]:
    return {q.family for q in questions}
