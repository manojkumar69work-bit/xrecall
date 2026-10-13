"""Generation, citation extraction, abstention — and the serializer both systems share.

Every answer cites passage IDs. That is not a UI nicety: citation precision/recall and the
unsupported-claim rate are computed against those IDs, and for the structured families the
strict version is computable from the fact table with no judge involved.

EXTRACTIVE, NOT GENERATED — AND WHY THAT IS THE HEADLINE

Six of the eight families answer with entity ids, change ids, incident ids, a boolean or an
item/status set. All of those are lifted out of retrieved passage TEXT with declared patterns,
so the end-to-end column costs nothing per run, is deterministic, and
`make corpus && make baseline && make train-embed && make distill-rerank && make eval`
reproduces the headline from a clean checkout — which is what Part 14 asks for and what an
LLM in the scoring loop cannot give. A generator can be added later as a separate flagged
column; it must not become the headline number, for the same reason no judge is allowed near
one.

Two consequences to state plainly rather than discover later:

  - **An extractor cannot hallucinate.** Every value it returns was read out of a passage it
    cites, which is asserted here rather than assumed (`_verify_extraction`). So the
    unsupported-claim rate is 0 by construction and the metric only starts to measure anything
    when a generator lands. Reporting 0% hallucination from this answerer would be true and
    worthless; `metrics.end_to_end` records it as unjudgeable instead.
  - **The end-to-end number is a retrieval number.** The extractor only sees what was
    retrieved, so a missing service card is a missing dependent and a missing changelog chunk
    is a missing change id. That is the intended reading of the ablation table: each row's
    end-to-end column is what that retriever made answerable.

THE FAMILY IS NEVER PASSED IN

`route()` decides what kind of answer to produce from the QUESTION TEXT alone. Handing the
answerer `question.family` would make family 8 trivially detectable — the generator wrote both
the answerable phrasings and the unanswerable ones, so routing on a label would leak its
templates into the system under test and abstention would measure nothing. Family 8's two modes
deliberately mimic other families' phrasings, they route to those families' answer types, and
what catches them is the evidence threshold and an empty extraction — never the router.

Router accuracy against the true family is a reported number (`route_accuracy`), because a
router that silently misroutes 20% of family 4 would show up as a temporal-change failure and
be read as a retrieval problem.

THE ABSTENTION THRESHOLD IS NOT SET HERE

`ABSTAIN_THRESHOLD` is None until `tune_abstention` has been run on DEV and the value written
into results/ (pitfall 13). A default baked into this module would be a number nobody measured
that every later table inherits. Until then `answer()` abstains only where extraction came back
empty, which is honest and is not an abstention policy.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date
from functools import lru_cache

from xrecall_bench import metrics

# How many passages an answer may cite. Families 1 and 2 are scored BY their passage set, so an
# answerer that cited all 20 retrieved passages would score recall 1.0 for free and the column
# would measure k rather than the system. The budget is what makes that number mean something;
# citation precision is reported beside it so the trade stays visible. Declared, not tuned — a
# citation budget fitted on dev would be fitting the answer format to the labels.
CITATION_BUDGET = 5

# Set by tuning on DEV, once, and reported on TEST (pitfall 13). See the module docstring.
ABSTAIN_THRESHOLD: float | None = None

# The sweep `tune_abstention` walks. Wide and coarse on purpose: the curve is what gets
# reported, and a fine grid invites picking a threshold off noise in the dev cohort.
ABSTAIN_GRID = tuple(round(0.05 * i, 2) for i in range(21))

# Words that carry no evidence about whether the corpus contains an answer. Deliberately short:
# a long list is a hand-tuned retrieval component hiding inside an answerer, and IDF already
# demotes anything that appears everywhere.
_STOPWORD_TEXT = """
a an and are as at be been between by can did do does for from had has have how in is it its of
on or our that the their them these this to was we were what when which who why will with you
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


# --------------------------------------------------------------------------------------
# Surface forms. One regex per rendered line, each shown with the line it parses, because a
# silent pattern miss reads exactly like a retrieval miss in the end-to-end column.
# --------------------------------------------------------------------------------------

# "## payments-api"
SERVICE_CARD = re.compile(r"^##\s+([a-z][a-z0-9-]*)\s*$", re.MULTILINE)
# "- Tier: **1**"
TIER = re.compile(r"^-\s+Tier:\s+\*\*(\d+)\*\*", re.MULTILINE)
# "- Depends on: catalog-cache (critical), fraud-api (critical)"   |  "...: none"
DEPENDS_ON = re.compile(r"^-\s+Depends on:\s+(.+)$", re.MULTILINE)
# "- Depended on by: payments-api (critical)"                      |  "...: none"
DEPENDED_ON_BY = re.compile(r"^-\s+Depended on by:\s+(.+)$", re.MULTILINE)
EDGE_ITEM = re.compile(r"([a-z][a-z0-9-]*)\s+\([a-z]+\)")
# "- `2025-03-04` **CHG-10253** [migration] checkout-api: backfill v1.2.3 over 1400000 rows"
CHANGE_LINE = re.compile(
    r"`(\d{4}-\d{2}-\d{2})`\s+\*\*(CHG-\d+)\*\*\s+\[[a-z]+\]\s+([a-z][a-z0-9-]*):")
# "# INC-2036: Degraded writes on checkout-api"  /  "...during INC-2036:"
INCIDENT_ID = re.compile(r"\b(INC-\d+)\b")
# "**Severity:** 2  •  **Date:** 2025-02-28  •  ..."
INCIDENT_DATE = re.compile(r"\*\*Date:\*\*\s+(\d{4}-\d{2}-\d{2})")
# "- **AI-5084** [open] (INC-2038, checkout-api) Size the connection pool ..."
ACTION_ITEM = re.compile(
    r"\*\*(AI-\d+)\*\*\s+\[(open|closed)\]\s+\((INC-\d+),\s*([a-z][a-z0-9-]*)\)")
# "Paging threshold for this service: **75**."  /  "...paging threshold of 75 messages"
THRESHOLD_FIELD = re.compile(
    r"[Pp]aging threshold(?: for this service)?:?\s+(?:\*\*)?(\d+)(?:\*\*)?")
THRESHOLD_PROSE = re.compile(r"paging threshold of (\d+)")
# "Escalation target: `payments-secondary`."  /  "escalate to payments-secondary."
ESCALATION_FIELD = re.compile(r"Escalation target:\s+`([a-z][a-z0-9-]*)`")
ESCALATION_PROSE = re.compile(r"escalate to `?([a-z][a-z0-9-]*)`?")
# "- Scope: `team:checkout` (all of checkout-api, checkout-cache, ...)"
FREEZE_SCOPE = re.compile(r"^-\s+Scope:\s+`team:([a-z][a-z0-9-]*)`\s+\(all of ([^)]+)\)", re.MULTILINE)
# "- Window: `2026-08-03` to `2026-08-08`"
FREEZE_WINDOW = re.compile(r"^-\s+Window:\s+`(\d{4}-\d{2}-\d{2})`\s+to\s+`(\d{4}-\d{2}-\d{2})`",
                           re.MULTILINE)
# "- Reason: peak readiness"
FREEZE_REASON = re.compile(r"^-\s+Reason:\s+(.+?)\s*$", re.MULTILINE)
# "- An approved exception exists: **EXC-4401**."
FREEZE_EXCEPTION = re.compile(r"An approved exception exists:\s+\*\*(EXC-\d+)\*\*")


# --------------------------------------------------------------------------------------
# Question forms. The router reads these and nothing else — see the module docstring.
# --------------------------------------------------------------------------------------

Q_PROCEDURE = re.compile(r"^What is the documented procedure to (?P<phrase>.+) on "
                         r"(?P<service>[a-z][a-z0-9-]*)\?$")
Q_DUP_THRESHOLD = re.compile(r"For (?P<service>[a-z][a-z0-9-]*) specifically, what number does "
                             r"that procedure page at\?")
Q_DUP_ESCALATION = re.compile(r"Which rotation does the (?P<service>[a-z][a-z0-9-]*) one tell "
                              r"you to escalate to\?")
Q_BLAST_RADIUS = re.compile(r"take (?P<service>[a-z][a-z0-9-]*) down for maintenance")
Q_UPSTREAM = re.compile(r"Which services does (?P<service>[a-z][a-z0-9-]*) depend on")
Q_TEMPORAL = re.compile(r"Between the (?P<start>.+?) and the (?P<end>.+?) incidents on "
                        r"(?P<service>[a-z][a-z0-9-]*),")
Q_CAUSAL = re.compile(r"^(?P<service>[a-z][a-z0-9-]*) is throwing (?P<signature>.+) again\.")
Q_POLICY = re.compile(r"Can we ship a deploy to (?P<service>[a-z][a-z0-9-]*) today\?"
                      r"(?:\s+Someone mentioned a (?P<reason>.+?) freeze)?")
Q_SYNTHESIS = re.compile(r"List every action item raised by (?P<service>[a-z][a-z0-9-]*) "
                         r"incidents between (?P<start>.+?) and (?P<end>.+?), and say")
# Family 8's plausible_but_absent mode wears this shape. It routes to the SAME answer type as
# the near-duplicate threshold question on purpose: the router must not be the thing that
# catches it, or abstention would be measuring the generator's phrasing.
Q_ABSENT_THRESHOLD = re.compile(r"What number does the runbook for (?P<phrase>.+) on "
                                r"(?P<service>[a-z][a-z0-9-]*) page at\?")

# (pattern, answer type). Order is the resolution order; the first match wins.
ROUTES = (
    (Q_PROCEDURE, "passage_set"),
    (Q_DUP_THRESHOLD, "scalar_threshold"),
    (Q_ABSENT_THRESHOLD, "scalar_threshold"),
    (Q_DUP_ESCALATION, "scalar_rotation"),
    (Q_BLAST_RADIUS, "service_id_set:dependents"),
    (Q_UPSTREAM, "service_id_set:dependencies"),
    (Q_TEMPORAL, "change_id_set"),
    (Q_SYNTHESIS, "item_set_with_status"),
    (Q_POLICY, "boolean_with_citations"),
    (Q_CAUSAL, "incident_id_set"),
)

# What a routed answer type is scored as. The two scalar routes are near-duplicate questions,
# which Part 3 scores by PASSAGE recall — the scalar rides along as `answer_value_match`.
SCORED_AS = {
    "passage_set": "passage_set",
    "scalar_threshold": "passage_set",
    "scalar_rotation": "passage_set",
    "service_id_set:dependents": "service_id_set",
    "service_id_set:dependencies": "service_id_set",
    "change_id_set": "change_id_set",
    "incident_id_set": "incident_id_set",
    "boolean_with_citations": "boolean_with_citations",
    "item_set_with_status": "item_set_with_status",
}

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")

# How far the dependency walk goes. Two, because that is what family 3 is generated at
# (`questions._multi_hop` traverses 2 hops); the one-hop answer is a different question and
# answering it would be a systematic miss on exactly the instances the family exists to test.
MAX_HOPS = 2


def route(question: str) -> str:
    """Answer type for a question, from its text alone. Never from `question.family`.

    Falls back to `passage_set` — returning the passages themselves — when nothing matches.
    An unroutable question is a real outcome (a phrasing the generator changed, a hand-written
    transfer-set question), and the fallback is the one answer that is never wrong about its
    own type: here are the passages, decide for yourself.
    """
    for pattern, answer_type in ROUTES:
        if pattern.search(question):
            return answer_type
    return "passage_set"


def route_accuracy(questions_) -> dict:
    """Router agreement with the true family, per family — a reported number, not an assumption.

    Family 8 is excluded and counted: its questions are SUPPOSED to route to another family's
    answer type, so scoring the router against `unanswerable` would call the design a bug.
    """
    hits: dict[str, list[int]] = {}
    for q in questions_:
        if metrics.ANSWER_TYPE[q.family] == "abstain":
            continue
        scored_as = SCORED_AS[route(q.text)]
        hits.setdefault(q.family, []).append(int(scored_as == metrics.ANSWER_TYPE[q.family]))
    per_family = {f: sum(v) / len(v) for f, v in sorted(hits.items())}
    total = [x for v in hits.values() for x in v]
    return {
        "overall": sum(total) / len(total) if total else 0.0,
        "by_family": per_family,
        "n": len(total),
        "excluded_unanswerable": sum(
            1 for q in questions_ if metrics.ANSWER_TYPE[q.family] == "abstain"),
    }


# --------------------------------------------------------------------------------------
# Evidence and abstention
#
# ONE score, ONE threshold. The alternative — a phrase matcher for family 8's
# plausible_but_absent mode plus a score for its nonexistent_entity mode — would be two knobs
# that both have to be tuned and neither of which can be reported as "the" abstention policy.
# --------------------------------------------------------------------------------------

def _tokens(text: str) -> list[str]:
    """Lowercased alphanumeric tokens, splitting identifiers apart.

    `identity.drain_queue.primary` becomes {identity, drain, queue, primary} so a question
    about working off a queue backlog can find its evidence in a runbook that never says the
    word "queue" outside a topic name.
    """
    return [t for t in re.split(r"[^a-z0-9-]+", text.lower()) if t]


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokens(text) if t not in STOPWORDS and len(t) > 1}


@lru_cache(maxsize=4)
def _idf(corpus) -> dict[str, float]:
    """Inverse document frequency over passages. Built from the corpus, never from labels.

    An unseen token — the invented service in family 8's `nonexistent_entity` mode — gets the
    maximum weight, which is the whole point: "checkout-relay" appearing nowhere is a much
    stronger signal that the corpus cannot answer than "team" appearing everywhere is that it
    can. A flat token-overlap score gets that backwards and abstains on nothing.
    """
    df: dict[str, int] = {}
    for passage in corpus.passages.values():
        for token in set(_tokens(passage.text)):
            df[token] = df.get(token, 0) + 1
    n = max(1, len(corpus.passages))
    return {t: math.log(n / (1 + c)) for t, c in df.items()}


def _max_idf(corpus) -> float:
    return math.log(max(1, len(corpus.passages)) / 1)


def _slots(question: str) -> str:
    """The parts of the question the router parsed as its subject — service, procedure phrase,
    error signature, dates — or the whole question when no form matched.

    The template words around them ("What number does the runbook for ... page at?") are the
    question's FORM, which the router already consumed; they occur in every runbook, so scoring
    them let any passage about the right service cover most of a question asking for a procedure
    that service does not have. The first dev tune over whole questions bought F1 0.32 with a 51%
    false-abstain rate. Read from the question text alone, like `route` — never the family.

    What this cannot separate, by construction: questions are deliberately NOT phrased in the
    runbooks' wording, so "get more disk space on X" covers the same few tokens whether X has that
    runbook (family 1) or not (family 8, plausible_but_absent). That gap is reported, not tuned.
    """
    for pattern, _ in ROUTES:
        match = pattern.search(question)
        if match:
            # Date slots are left out. They are constraints the extractor applies, and an empty
            # extraction already abstains on its own; as evidence they are worse than nothing — a
            # synthesis range bound appears in no passage at all, and with dates in every temporal
            # and synthesis question scored ~0.13 on dev and abstained.
            return " ".join(v for v in match.groupdict().values() if v and not _pretty_to_iso(v))
    return question


def evidence_score(question: str, passages: list[str], corpus) -> float:
    """How much of the question the retrieved passages actually cover, in [0, 1].

    IDF-weighted coverage against the BEST single passage rather than the union: a question is
    answerable when some passage is about it, and a union over twenty passages can assemble
    coverage out of twenty documents that each share one common word with the question.

    This is the number `should_abstain` thresholds, and it is the only abstention signal in the
    system. Retrieval SCORES are deliberately not used: they are not comparable between BM25,
    dense and RRF, so a threshold tuned on one ablation row would mean something different on
    the next one and the abstention column would move for reasons that are not abstention.
    """
    wanted = _content_tokens(_slots(question))
    if not wanted:
        return 0.0
    idf = _idf(corpus)
    ceiling = _max_idf(corpus)
    weights = {t: idf.get(t, ceiling) for t in wanted}
    total = sum(weights.values())
    best = 0.0
    for pid in passages:
        passage = corpus.passages.get(pid)
        if passage is None:
            continue
        present = set(_tokens(passage.text))
        covered = sum(w for t, w in weights.items() if t in present)
        best = max(best, covered / total)
    return best


def should_abstain(question: str, passages: list[str], threshold: float, *, corpus) -> bool:
    """Family 8 — knowing the corpus does not contain the answer.

    The threshold is tuned on DEV and reported on TEST, once (pitfall 13). Report abstention
    P/R with the false-abstain rate on families 1-7, or the number means nothing —
    `metrics.abstention_prf` returns the two together so they cannot be separated.

    A `None` threshold means the tuning run has not happened yet and this abstains on nothing;
    it does not mean "abstain never" as a policy.
    """
    if threshold is None:
        return False
    return evidence_score(question, passages, corpus) < threshold


def tune_abstention(questions_, evidence: dict, grid=ABSTAIN_GRID) -> dict:
    """Sweep the threshold on DEV and return the whole curve, not just the pick.

    `evidence` is `{question_id: evidence_score}` — computed once by the caller over the dev
    cohort, because recomputing it per grid point is the same number twenty-one times.

    The chosen point maximises abstention F1, and the rows either side of it are reported so
    the trade is visible: every point of abstention recall is bought with false abstentions on
    families 1-7, and a table that shows only the argmax hides what it cost.
    """
    sweep = []
    for threshold in grid:
        predictions = {
            q.question_id: {"answer": None, "cited_passage_ids": [],
                            "abstained": evidence[q.question_id] < threshold}
            for q in questions_
        }
        row = metrics.abstention_prf(predictions, questions_)
        sweep.append({"threshold": threshold, **{
            k: row[k] for k in ("precision", "recall", "f1", "false_abstain_rate")}})
    scored = [r for r in sweep if r["f1"] is not None]
    best = max(scored, key=lambda r: r["f1"]) if scored else None
    return {"sweep": sweep, "best": best,
            "objective": "abstention f1, with the false-abstain rate reported beside it"}


# --------------------------------------------------------------------------------------
# Extraction. Each function sees only retrieved passage text.
# --------------------------------------------------------------------------------------

def _pretty_to_iso(text: str) -> str | None:
    """"28 February 2025" -> "2025-02-28". The inverse of `questions._pretty`."""
    match = re.match(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", text.strip())
    if not match:
        return None
    day, month, year = match.groups()
    if month.lower() not in MONTHS:
        return None
    return date(int(year), MONTHS.index(month.lower()) + 1, int(day)).isoformat()


def _texts(passages: list[str], corpus) -> list[tuple[str, str]]:
    """(passage_id, text) for the ids that resolve, in rank order."""
    return [(pid, corpus.passages[pid].text) for pid in passages if pid in corpus.passages]


def _service_graph(passages: list[str], corpus) -> tuple[dict, dict, dict]:
    """Dependency edges and tiers, read off whatever service cards were retrieved.

    Both directions are collected. A card states its own dependencies AND its own dependents,
    so `payments-api depends on checkout-api` is an edge discoverable from either end — and
    which end was retrieved is exactly what the graph row of the ablation changes.

    A chunk with no `## service` header cannot be attributed to a service and is skipped
    rather than guessed at; under structure-aware chunking the cards are whole, and if a
    chunking change ever splits them this is where the family-3 number would fall.
    """
    depends_on: dict[str, set[str]] = {}
    dependents: dict[str, set[str]] = {}
    tiers: dict[str, int] = {}
    for _pid, text in _texts(passages, corpus):
        header = SERVICE_CARD.search(text)
        if not header:
            continue
        sid = header.group(1)
        tier = TIER.search(text)
        if tier:
            tiers[sid] = int(tier.group(1))
        for pattern, forward in ((DEPENDS_ON, True), (DEPENDED_ON_BY, False)):
            line = pattern.search(text)
            if not line:
                continue
            for other in EDGE_ITEM.findall(line.group(1)):
                upstream, downstream = (other, sid) if forward else (sid, other)
                depends_on.setdefault(downstream, set()).add(upstream)
                dependents.setdefault(upstream, set()).add(downstream)
    return depends_on, dependents, tiers


def _walk(edges: dict, start: str, hops: int) -> set[str]:
    """Transitive closure to `hops`, excluding the starting service."""
    reached: set[str] = set()
    frontier = {start}
    for _ in range(hops):
        frontier = {n for node in frontier for n in edges.get(node, ())} - reached - {start}
        if not frontier:
            break
        reached |= frontier
    return reached


def _extract_services(question: str, passages: list[str], corpus, direction: str) -> tuple:
    """Families 3's two variants — `dependents` (blast radius) and `dependencies` (upstream).

    Direction comes from the question's phrasing, never from a config. Pitfall 12 is having
    these backwards, and a system that does answers both variants with the other one's answer:
    plausible, stable, and wrong in both directions at once.

    The tier-1 filter applies ONLY to the blast-radius variant, because only that question asks
    for it ("which tier-1 services would be affected and have their on-call paged"). A service
    whose card was not retrieved has no known tier and is dropped — the tier lives on a
    different card from the edge that reached it, which is the multi-store dependency this
    family is built to test.
    """
    match = (Q_BLAST_RADIUS if direction == "dependents" else Q_UPSTREAM).search(question)
    if not match:
        return [], []
    subject = match.group("service")
    depends_on, dependents, tiers = _service_graph(passages, corpus)
    reached = _walk(dependents if direction == "dependents" else depends_on, subject, MAX_HOPS)
    if direction == "dependents":
        reached = {s for s in reached if tiers.get(s) == 1}
    cited = [
        pid for pid, text in _texts(passages, corpus)
        if (m := SERVICE_CARD.search(text)) and (m.group(1) in reached or m.group(1) == subject)
    ]
    return sorted(reached), cited


def _extract_changes(question: str, passages: list[str], corpus) -> tuple:
    """Family 4 — change ids inside the window, read off the changelog lines themselves.

    The window is `start < date <= end`: the question asks what changed BETWEEN two incidents,
    so a change on the day of the opening incident is before the interval and one on the day of
    the closing incident is inside it. `questions._temporal_change` generates the gold the same
    way. Family 7 uses the OPPOSITE convention on purpose (see `_extract_action_items`) — one
    shared convention would silently lose a boundary item in whichever family it did not fit.

    The date is on the line, so no cross-passage join is needed and the filter is exact. That
    is what separates this family from family 7, where the dates are a document away.
    """
    match = Q_TEMPORAL.search(question)
    if not match:
        return [], []
    start = _pretty_to_iso(match.group("start"))
    end = _pretty_to_iso(match.group("end"))
    service = match.group("service")
    if not (start and end):
        return [], []
    found: dict[str, str] = {}
    for pid, text in _texts(passages, corpus):
        for when, change_id, subject in CHANGE_LINE.findall(text):
            if subject == service and start < when <= end:
                found.setdefault(change_id, pid)
    return sorted(found), sorted(set(found.values()))


def _extract_incidents(question: str, passages: list[str], corpus) -> tuple:
    """Family 5 — every prior incident on this service carrying the quoted signature.

    The signature is matched as a literal substring of the passage, which is what the corpus
    renders. The threads that discuss the same incident in other words ("that pool thing
    again") are what the dense retriever is for and what BM25 misses — they do not carry the
    signature, so they do not add ids here, but they do change WHICH postmortems get retrieved.
    """
    match = Q_CAUSAL.search(question)
    if not match:
        return [], []
    signature = match.group("signature").strip()
    service = match.group("service")
    found: dict[str, str] = {}
    for pid, text in _texts(passages, corpus):
        if signature not in text or service not in text:
            continue
        for incident_id in INCIDENT_ID.findall(text):
            found.setdefault(incident_id, pid)
    return sorted(found), sorted(set(found.values()))


def _extract_action_items(question: str, passages: list[str], corpus) -> tuple:
    """Family 7 — action items for this service, with status, and the date filter it cannot run.

    The window is `start <= date < end` here, matching `questions._synthesis`: the quarters are
    contiguous, so one of the two endpoints has to belong to the next window or every boundary
    item is claimed twice.

    THE LIMITATION IS THE POINT. An action-item line names its incident but not its DATE — the
    date is in that incident's header, a different passage. So the filter runs only where the
    header was ALSO retrieved, and items whose incident date is unknown are kept rather than
    dropped: dropping them would trade a precision loss for a recall loss and hide the gap.
    `unfiltered` counts them, and closing that gap is what decomposition (`retrieval/decompose.py`)
    is for — which is why this deliberately does the naive thing instead of reaching for the
    incident table.
    """
    match = Q_SYNTHESIS.search(question)
    if not match:
        return {}, [], 0
    start = _pretty_to_iso(match.group("start"))
    end = _pretty_to_iso(match.group("end"))
    service = match.group("service")
    if not (start and end):
        return {}, [], 0

    incident_dates: dict[str, str] = {}
    for _pid, text in _texts(passages, corpus):
        when = INCIDENT_DATE.search(text)
        if when:
            for incident_id in INCIDENT_ID.findall(text):
                incident_dates.setdefault(incident_id, when.group(1))

    items: dict[str, str] = {}
    cited: set[str] = set()
    unfiltered = 0
    for pid, text in _texts(passages, corpus):
        for item_id, status, incident_id, subject in ACTION_ITEM.findall(text):
            if subject != service:
                continue
            when = incident_dates.get(incident_id)
            if when is None:
                unfiltered += 1
            elif not (start <= when < end):
                continue
            items[item_id] = status
            cited.add(pid)
    return dict(sorted(items.items())), sorted(cited), unfiltered


def _extract_policy(question: str, passages: list[str], corpus) -> tuple:
    """Family 6 — can this deploy ship today?

    The rule is the change-management clause, not a string search: a deploy is permitted unless
    an ACTIVE freeze covers the service with no approved exception. An expired freeze permits
    regardless of its ticket, which is why the answer cannot be read off the presence of an
    "EXC-" string in a retrieved passage — and both traps exist in the corpus (a team with an
    expired freeze that HAS an exception, and one with an active freeze that has NONE).

    "Today" is the corpus's frozen now, so the window comparison is deterministic and the
    answer does not change with the wall clock.

    Where the question names a reason and several freezes cover the service, the ACTIVE one
    governs: an expired freeze governs nothing. `questions._policy_constraint` labels each
    question from the single freeze that generated it, so on a team whose active and expired
    freezes share a reason the label and this rule can disagree — that is a property of the
    labels, measured in the eval run rather than fitted around here.
    """
    match = Q_POLICY.search(question)
    if not match:
        return None, []
    service = match.group("service")
    today = corpus.frozen_now

    covering = []
    for pid, text in _texts(passages, corpus):
        scope = FREEZE_SCOPE.search(text)
        window = FREEZE_WINDOW.search(text)
        if not (scope and window):
            continue
        services = {s.strip() for s in scope.group(2).split(",")}
        if service not in services:
            continue
        reason = FREEZE_REASON.search(text)
        covering.append({
            "passage_id": pid,
            "active": window.group(1) <= today <= window.group(2),
            "exception": FREEZE_EXCEPTION.search(text) is not None,
            "reason": reason.group(1) if reason else "",
        })

    if not covering:
        # No freeze found in what was retrieved. Nothing blocks a deploy that nothing covers,
        # but this is also what a retrieval miss looks like — which is why it is reported as an
        # answer with thin citations rather than as a confident True with none.
        return None, []

    active = [f for f in covering if f["active"]]
    governing = active[0] if active else covering[0]
    allowed = (not governing["active"]) or governing["exception"]
    clause = [pid for pid, text in _texts(passages, corpus)
              if "approved exception ticket" in text or "change freeze" in text.lower()]
    return allowed, sorted({governing["passage_id"], *clause[:2]})


def _extract_scalar(question: str, passages: list[str], corpus, field: str) -> tuple:
    """Family 2 — the threshold or the escalation target for THIS service.

    The near-duplicate trap in one function: every sibling service has a runbook with the same
    wording and a different number, so the passage is chosen by whether it names the question's
    service, and only then is the field read. Reading the field first and the service never is
    precisely the failure the family was built to catch.
    """
    match = (Q_DUP_THRESHOLD if field == "threshold" else Q_DUP_ESCALATION).search(question)
    subject = match.group("service") if match else None
    if subject is None:
        absent = Q_ABSENT_THRESHOLD.search(question)
        subject = absent.group("service") if absent else None
    if subject is None:
        return None, []
    patterns = ((THRESHOLD_FIELD, THRESHOLD_PROSE) if field == "threshold"
                else (ESCALATION_FIELD, ESCALATION_PROSE))
    for pid, text in _texts(passages, corpus):
        if subject not in text:
            continue
        for pattern in patterns:
            hit = pattern.search(text)
            if hit:
                value = hit.group(1)
                return (int(value) if field == "threshold" else value), [pid]
    return None, []


def _verify_extraction(value, cited: list[str], corpus) -> bool:
    """Every returned value must be findable in a cited passage.

    An extractor cannot hallucinate, but it can cite the wrong passage for a value it read
    somewhere else, and that would quietly inflate citation precision while looking like a
    grounded answer. Checked here so the claim "the citations are where the answer came from"
    is enforced rather than asserted. Booleans are exempt: `True` is a conclusion drawn from a
    window comparison, not a string in a document.
    """
    if value is None or isinstance(value, bool):
        return True
    values = (list(value.keys()) if isinstance(value, dict)
              else list(value) if isinstance(value, (list, tuple, set)) else [value])
    blob = " ".join(corpus.passages[pid].text for pid in cited if pid in corpus.passages)
    return all(str(v) in blob for v in values)


# --------------------------------------------------------------------------------------
# The answerer
# --------------------------------------------------------------------------------------

def answer(question: str, passages: list[str], corpus, *,
           threshold: float | None = ABSTAIN_THRESHOLD) -> dict:
    """Return {answer, cited_passage_ids, abstained} — plus the fields the eval row wants.

    `passages` is the retriever's ranked passage ids. The signature takes the corpus because
    extraction needs passage TEXT, and passing the text in instead would let the citations and
    the strings they were read from come from two different places.

    Abstains in two cases, and reports which: the evidence score fell below a TUNED threshold,
    or extraction came back empty for a family whose answer is not the passage set. The second
    is not a policy — it is the answerer having nothing to say — and it is the only one active
    before `tune_abstention` has run.
    """
    routed = route(question)
    scored_as = SCORED_AS[routed]
    value, cited, unfiltered = None, [], 0

    if routed == "scalar_threshold":
        value, cited = _extract_scalar(question, passages, corpus, "threshold")
    elif routed == "scalar_rotation":
        value, cited = _extract_scalar(question, passages, corpus, "rotation")
    elif routed.startswith("service_id_set:"):
        value, cited = _extract_services(question, passages, corpus, routed.split(":")[1])
    elif routed == "change_id_set":
        value, cited = _extract_changes(question, passages, corpus)
    elif routed == "incident_id_set":
        value, cited = _extract_incidents(question, passages, corpus)
    elif routed == "item_set_with_status":
        value, cited, unfiltered = _extract_action_items(question, passages, corpus)
    elif routed == "boolean_with_citations":
        value, cited = _extract_policy(question, passages, corpus)

    if scored_as == "passage_set":
        # The answer IS the passage set; the scalar (family 2) rides along. The budget is what
        # keeps the recall column from measuring k — see CITATION_BUDGET. The scalar's own source
        # passage keeps its slot: the scalar can be read from below the budget (the right
        # service's runbook ranked sixth), and citing only the top five would cite a value
        # from a passage that is not in the citations.
        source = list(cited)
        cited = (source + [p for p in passages if p not in source])[:CITATION_BUDGET]
    elif not cited:
        cited = list(passages[:CITATION_BUDGET])

    empty = value is None or (hasattr(value, "__len__") and len(value) == 0)
    low_evidence = should_abstain(question, passages, threshold, corpus=corpus)
    abstained = bool(low_evidence or (scored_as != "passage_set" and empty))

    if not _verify_extraction(value, cited, corpus):
        raise AssertionError(
            f"extracted {value!r} is not present in its cited passages {cited} — the citations "
            f"and the extraction have come apart")

    return {
        "answer": None if abstained else value,
        "cited_passage_ids": [] if abstained else cited,
        "abstained": abstained,
        # Claims carry the passage a value was read from, and no fact_id: mapping a value back
        # to a fact means reading the fact table, which is the gold. `metrics` therefore counts
        # them as unjudgeable rather than scoring an extractor against the labels it is being
        # graded on — see the module docstring on why the strict rate is 0 here by construction.
        "claims": [{"fact_id": None, "text": str(v), "source_passages": cited}
                   for v in (value if isinstance(value, (list, tuple)) else
                             list(value) if isinstance(value, dict) else
                             [] if value is None else [value])] if not abstained else [],
        "answer_type": routed,
        "scored_as": scored_as,
        "evidence": evidence_score(question, passages, corpus),
        "abstained_on": "evidence" if low_evidence else ("no_extraction" if abstained else None),
        "unfiltered_items": unfiltered,
    }


# --------------------------------------------------------------------------------------
# THE SERIALIZER (Part 10)
#
# One formatting function, imported by both the X-World trajectory collector and the live
# `search_runbooks` tool — exactly as `distill/prompt.py` is the single template in X-World.
#
# Why it lives here: X-World's student was behavior-cloned on tool results in one specific
# shape — a particular header format, ordering, and passage length. Swapping in this retriever
# changes that shape (structure-aware chunk boundaries, reranked ordering, different result
# count) and the student can regress EVEN WHEN RETRIEVAL GOT STRICTLY BETTER. Read as "my
# retriever made the agent worse", it costs a week of debugging retrieval quality that was
# never the problem.
# --------------------------------------------------------------------------------------

# X-World's read tools return `{"rows": [...], "count": n, "truncated": bool}` and the student
# saw every tool result in that envelope (`xworld_env/tools.py:_truncate`). X-World has no
# `search_runbooks` yet — Part 10 adds it — so `xworld_v1` is that envelope and not a guess at
# a format that does not exist. MAX_ROWS there is the reason `count` and `truncated` are part
# of the shape rather than decoration.
XWORLD_MAX_ROWS = 10

STYLES = ("xworld_v1", "xrecall_v1")


def serialize_results(passages: list[str], *, style: str = "xworld_v1", corpus=None) -> str:
    """Format retrieval results for consumption by an agent's tool-result channel.

    `style` exists so the Part 10 controls are runnable by construction:
      - format-only control: old retriever's results, new format -> any drop is pure interface
        mismatch, zero retrieval difference.
      - content-only control: new retriever's results, old format -> any drop is genuinely
        about which passages came back.

    Run both before touching the retriever.

    The two styles differ in SHAPE ONLY where they can: same rows, same order, same truncation
    rule. Anything else and the controls stop isolating what they claim to isolate.
    """
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; have {list(STYLES)}")
    if corpus is None:
        raise ValueError("serialize_results needs the corpus to resolve passage text")

    kept = [(pid, corpus.passages[pid]) for pid in passages[:XWORLD_MAX_ROWS]
            if pid in corpus.passages]

    if style == "xworld_v1":
        return json.dumps({
            "rows": [{"id": pid, "source": p.source_doc, "text": p.text} for pid, p in kept],
            "count": len(kept),
            "truncated": len(passages) > XWORLD_MAX_ROWS,
        }, ensure_ascii=False)

    lines = []
    for rank, (pid, p) in enumerate(kept, start=1):
        heading = " > ".join(p.heading_path) if p.heading_path else p.source_doc
        lines.append(f"[{rank}] {pid} — {heading}\n{p.text}")
    if len(passages) > XWORLD_MAX_ROWS:
        lines.append(f"({len(passages) - XWORLD_MAX_ROWS} further results not shown)")
    return "\n\n".join(lines)
