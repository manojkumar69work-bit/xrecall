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

