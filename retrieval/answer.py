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

