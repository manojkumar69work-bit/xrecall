"""The eight question families, their gold labels, and the entity-disjoint cohort split.

Six of the eight are programmatically checkable because their answers are entity sets, IDs or
dates — not prose. That is deliberate and it is the rhyme with X-World's verifier: it keeps the
LLM judge out of the headline number. Only family 7's prose summary needs a judge, and it is
reported in its own flagged column, never folded into the average (pitfall 11).

Questions are generated FROM facts, so `gold_facts` is assigned by construction. The gold
passage set is derived from it at eval time via `Corpus.relevant_passages` — never stored here.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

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


def generate(corpus, seed: int) -> list[Question]:
    """Generate questions from the fact table. Never from the passage text."""
    raise NotImplementedError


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


def split_by_entity_cohort(questions: list[Question], seed: int) -> dict[str, list[Question]]:
    """Partition entities into train/dev/test cohorts, then route questions by entity."""
    raise NotImplementedError


def entities_in(questions: list[Question]) -> set[str]:
    """Union of entity ids touched. Used by the disjointness test."""
    raise NotImplementedError


def families_present(questions: list[Question]) -> set[Family]:
    raise NotImplementedError
