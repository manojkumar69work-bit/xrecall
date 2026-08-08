"""The corpus generator, and the single source of truth for relevance.

Deterministic from a seed: same seed produces a byte-identical corpus, asserted in tests and
hashed into `results/corpus_hash.json`. Every number downstream is only meaningful relative to
that hash, so the generator is versioned and the hash is re-asserted after any change to it.

Provenance is written in from the first line, not retrofitted. Each generated fact records
which passages state or imply it; questions are generated *from facts*; therefore the gold
passage set is known by construction and no one ever annotates anything.

THE INTEGRITY RULE FOR THIS FILE
--------------------------------
`relevant_passages(question)` is the *only* relevance function in the project. The negative
miner imports it. The evaluator imports it. The leaderboard imports it. The moment mining
excludes candidates by one definition while eval scores by another, the fine-tuning delta you
report is measuring the disagreement between two functions rather than a model improving —
and it looks exactly like a model that didn't learn anything.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

# Bump on any change to generation logic. A corpus hash is only comparable within a version.
GENERATOR_VERSION = "0.1.0"

# Frozen "now" — the temporal family does date arithmetic and it must be reproducible.
FROZEN_NOW = date(2026, 8, 1)


# --------------------------------------------------------------------------------------
# Stores (Part 2). Target 8-12k passages: large enough that retrieval is a real problem,
# small enough to re-index in minutes on an M4.
# --------------------------------------------------------------------------------------

STORE_TARGETS = {
    "services":   60,     # tier, owner, rotation, dependency edges (the DAG in graph.py)
    "runbooks":   120,    # single-hop lookups — and the near-duplicate trap
    "postmortems": 400,   # timeline, root cause, contributing factors, action items
    "changelog":  3000,   # deploys / config changes / migrations, timestamped
    "alerts":     200,    # definitions + firing history, ties symptoms to services
    "threads":    600,    # noisy chat transcripts — where BM25 loses and dense wins
    "policies":   4,      # reused verbatim from X-World: change mgmt, alerting, paging, capacity
}

# The two decisions that make or break the corpus:
#
# 1. NEAR-DUPLICATES. Each procedural runbook is generated for 3-5 services with near-identical
#    wording and DIFFERENT correct values — thresholds, queue names, escalation targets. This is
#    what makes off-the-shelf embeddings visibly fail, what makes hard-negative mining produce
#    real negatives, and what makes the fine-tuning delta worth reporting. Without it BM25 scores
#    ~0.9 nDCG and there is no project. Check this at the end of week 2, not week 5.
#
# 2. THREADS ARE DELIBERATELY NOISY. Misspellings, abbreviations, the answer stated once in
#    passing in a reply. Runbooks are keyword-rich so BM25 handles them; threads are the
#    opposite. That asymmetry is what makes the hybrid ablation produce different rows instead
#    of three copies of the same number.
NEAR_DUPLICATE_FANOUT = (3, 5)


@dataclass
class Fact:
    """One atomic fact, and every passage that carries it.

    `passage_ids` IS the gold label. It is populated by the generator at the moment the fact is
    rendered into text — never later, never by hand.
    """

    fact_id: str
    kind: str                          # threshold | owner | dependency | root_cause | action_item | ...
    subject: str                       # entity id, resolvable against the service catalog
    value: Any
    passage_ids: list[str] = field(default_factory=list)
    valid_from: date | None = None     # temporal family needs this
    valid_to: date | None = None


@dataclass
class Passage:
    """A chunk as it will be indexed. `entity_ids` is filled by graph.link_entities()."""

    passage_id: str
    store: str
    text: str
    entity_ids: list[str] = field(default_factory=list)
    source_doc: str = ""
    heading_path: tuple[str, ...] = ()  # non-empty under structure-aware chunking


def generate(seed: int, out_dir: str) -> "Corpus":
    """Generate the corpus deterministically and write it, with the fact table, to `out_dir`."""
    raise NotImplementedError


class Corpus:
    """Loaded corpus: passages, the fact table, and the relevance function over both."""

    def __init__(self, path: str):
        self.passages: dict[str, Passage] = {}
        self.facts: dict[str, Fact] = {}
        raise NotImplementedError

    def hash(self) -> str:
        """Stable hash of passages + fact table. Goes into results/; asserted in tests.

        Pitfall 18: a generator that drifts after labels are frozen invalidates everything
        silently. The hash is how you find out.
        """
        raise NotImplementedError

    # ---------------------------------------------------------------------------------
    # THE relevance function. Everything else in the project calls this one.
    # ---------------------------------------------------------------------------------

    def relevant_passages(self, question) -> set[str]:
        """Gold passage set for a question, expanded through the fact table at call time.

            {p for f in question.gold_facts for p in self.facts[f].passage_ids}

        Fact-level, never passage-level. The corpus deliberately restates the same fact across
        stores — a queue threshold appears in the runbook, in the postmortem that discovered it,
        and in a thread mentioning it in passing. Strict passage-ID scoring calls a retrieval of
        the postmortem a miss when the runbook was the labelled one. It is not a miss; it is the
        right information in a different document.

        This is the highest-cost silent error in the project (pitfall 2): restatement is uneven
        across families, so the noise is *correlated with the thing being measured* — it eats the
        fine-tuning delta and eats it unevenly.

        Never freeze the returned set to disk. Expand at eval time, every time.
        """
        raise NotImplementedError

    def fact_coverage(self, passage_id: str, question) -> int:
        """How many of the question's gold facts this passage carries.

        Graded relevance comes free: a passage covering 3 of 4 gold facts is more relevant than
        one covering 1. This is the nDCG gain term (metrics.py) — graded, not binary, because
        the labels are already there and graded nDCG is what a search engineer expects to see.
        """
        raise NotImplementedError

    def duplication_stats(self) -> dict:
        """Passages-per-fact distribution, per family. Reported in the README.

        The mirror image of pitfall 2: a fact restated in twelve passages makes recall@20
        trivially easy. If a family's facts are heavily duplicated, either report it or thin
        the restatement — same corpus-too-easy check, one level down.
        """
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# Chunking (Part 2). Sweep once, early, on the BM25 + off-the-shelf-dense baseline.
# Freeze the winner. NEVER re-tune after training starts — a chunking change invalidates
# every mined negative and every checkpoint (pitfall 5).
# --------------------------------------------------------------------------------------

CHUNKING_GRID = [
    {"size": s, "overlap": o} for s in (256, 512, 1024) for o in (0.0, 0.15)
] + [{"structure_aware": True}]


def chunk(doc: str, *, size: int = 512, overlap: float = 0.0, structure_aware: bool = False):
    """Split a document into passages.

    Structure-aware variant: split runbooks on headings, and NEVER split a markdown list item,
    a numbered step, or a code block. If one step exceeds the target size, overflow the chunk
    rather than cut the unit. A chunk ending mid-command at `sudo systemctl restart` retrieves
    for nothing; one carrying the full command and its expected output is an asset.

    Expect this variant to win the sweep. Report the size distribution it produces — variable
    length chunks change what batch sizes and sequence budgets mean downstream.
    """
    raise NotImplementedError
