"""Part 5 — hard-negative mining with an exact false-negative filter.

For each training question:
  1. top-50 from the BASELINE HYBRID retriever — not from the model about to be trained.
     Mining with the model you're training teaches it its own blind spots and gains collapse
     after epoch one (pitfall 7).
  2. drop everything in the gold set.
  3. drop everything whose linked facts overlap the gold facts. This is the exact
     false-negative filter provenance buys, and it uses `Corpus.relevant_passages` — the SAME
     function the evaluator uses. If mining excludes by fact overlap while eval scores by
     passage ID, training and grading run on different definitions of relevance and the
     reported delta measures their disagreement (pitfall 8, the training-side twin of pitfall 2).
  4. keep 8-16 as negatives.

LOG THE FRACTION DROPPED AS FALSE NEGATIVES. It is usually 10-30%, it goes in
results/negatives.csv, and it is the number that makes an interviewer sit up — everyone who has
done this without labels knows it is a real problem and has no idea what their rate was.

Writes data/negatives.jsonl (+ the false-negative log).

WHAT STEPS 2 AND 3 ACTUALLY ARE — the distinction the headline number lives in
------------------------------------------------------------------------------
Read literally, step 3 is a no-op. `Corpus.relevant_passages` already returns *every* passage
carrying *any* gold fact, so "drop the gold set" and "drop anything whose facts overlap the gold
facts" are the same set. Implementing it that way would produce a correct negatives file and a
false-negative rate of exactly 0.0%, and the number the spec asks for would be unreportable.

The two steps are different because they are two different *definitions of the gold set*, and the
gap between them is the thing being measured:

  step 2  the passages a label file would have listed — one canonical passage per gold fact, the
          one the generator wrote the fact into first. This is what mining looks like with
          annotations, or with provenance recorded as `passage_ids=[the passage I am writing]`.
  step 3  the fact-expanded set. Every restatement of a gold fact, anywhere in the corpus.

Everything step 3 removes that step 2 kept is a **false negative**: a passage that genuinely
answers the question, which a naive miner would hand to the training loop labelled "irrelevant".
That is the rate this script reports, and it is the same counterfactual the Part 3 relevance
attack ran — `strict_gold` is imported from it rather than re-derived, so the two numbers are
comparable and there is one definition of "what an annotator would have written".

The corollary is the reason the corpus is built the way it is: a *sibling* runbook passage —
near-identical wording, different threshold, different service — carries facts that are not gold
facts, so it survives both filters and becomes a negative. That is the hard negative the whole
project is aimed at, and `tests/test_negatives.py` pins it. The filter has to remove restatements
of the answer while keeping near-duplicates of the question. Nothing but fact-level provenance
can tell those two apart, because lexically they are the same thing.

Usage
-----
    python -m scripts.mine_negatives
    python -m scripts.mine_negatives --limit 40      # smoke run, writes nothing
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.attack_relevance import strict_gold


# Pitfall 7, and it is deliberately not a command-line flag. Negatives must come from the frozen
# baseline hybrid; mining them from `dense_ft` — the obvious "improvement" once a fine-tune exists,
# and the obvious way to run a second round — teaches the model its own blind spots and the gains
# collapse after the first epoch. A flag here is a foot-gun with a plausible-sounding name, so the
# config is frozen in source next to the reason.
MINING_CONFIG = "hybrid_rrf"

# The cohort. Also not a flag: these are training pairs, and mining dev or test would put
# eval-cohort passages into the training set while every entity-disjointness assertion in the
# project still passed.
SPLIT = "train"

DEPTH = 50                 # candidates per question, from the spec
PER_QUESTION = 16          # keep 8-16; cap at the top of the band
MIN_PER_QUESTION = 8       # below this a question is too thin to train on

# Gates. Both blocking ones are about the run being usable, not about the result being pretty.
#
# A false-negative rate of zero does not mean the mining was clean — it means the filter did
# nothing, which makes the project's central claim about provenance unsupported by its own data.
MIN_FALSE_NEGATIVE_RATE = 0.02
# Questions that could not be filled to MIN_PER_QUESTION. If many, --depth is too shallow and the
# training set is quietly thinner than it claims to be.
MIN_FILL_RATE = 0.80
# What the spec says to expect, checked against the families that restate facts at all — see the
# module docstring. Outside the band is a warning, never a failure: it is a property of the
# corpus's restatement density, which the Part 3 attack already measured and gated.
EXPECTED_BAND = (0.10, 0.30)


@dataclass
class Mined:
    """One question's mining record. `negatives` is what training sees; everything else is why."""

    question_id: str
    family: str
    text: str
    positives: list[str]            # the fact-expanded gold set — training's positive pool
    negatives: list[str]
    negative_ranks: list[int]       # rank in the baseline's top-DEPTH, for the hardness report
    candidates: int
    dropped_annotated: int          # step 2 — what a label file would have caught
    false_negatives: list[str] = field(default_factory=list)   # step 3 — what only provenance catches
    # The counterfactual batch: the negatives a miner WITHOUT the fact filter would have trained
    # on, same cap, same ranking. `naive_false` is the subset of them that carry a gold fact, and
    # it is the numerator of the headline rate. See the denominator section of the module docstring.
    naive_batch: list[str] = field(default_factory=list)
    naive_false: list[str] = field(default_factory=list)
    available: int = 0              # survivors of both filters, before the per-question cap
    shares_entity: int = 0          # of the kept negatives: how many name a question entity
    same_kind: int = 0              # ...carry a fact of the same kind as a gold fact
    same_store: int = 0             # ...come from a store the gold set also lives in

    @property
    def survivors(self) -> int:
        """Candidates a naive miner would have *considered* — the pool-rate denominator."""
        return self.candidates - self.dropped_annotated

    def to_json(self) -> dict:
        return {
            "question_id": self.question_id,
            "family": self.family,
            "split": SPLIT,
            "query": self.text,
            "positives": self.positives,
            "negatives": self.negatives,
            "negative_ranks": self.negative_ranks,
            "candidates": self.candidates,
            "dropped_annotated": self.dropped_annotated,
            # The false-negative log travels inside the data it describes. A separate log file is
            # one edit away from disagreeing with the negatives it is supposed to explain.
            "dropped_false_negative": self.false_negatives,
            "would_have_trained_on": self.naive_false,
        }


def passage_fact_kinds(corpus) -> dict[str, set[str]]:
    """`{passage_id: {fact kinds it carries}}` — for the hardness report only, never for filtering."""
    out: dict[str, set[str]] = {}
    for fact in corpus.facts.values():
        for pid in fact.passage_ids:
            out.setdefault(pid, set()).add(fact.kind)
    return out


def mine_one(corpus, question, ranked: list[str], *, per_question: int = PER_QUESTION,
             fact_kinds: dict[str, set[str]] | None = None) -> Mined | None:
    """Filter one candidate list into negatives. Pure — takes a ranking, returns the record.

    Separated from the retriever so the filter can be tested against a hand-built candidate list,
    which is the only way to assert what happens to a specific passage.

    Returns None for a question with no gold facts (family 8): there is no positive to pair a
    negative against, and a contrastive batch built from one would be training the model that the
    right answer is nothing.
    """
    gold = corpus.relevant_passages(question)
    if not gold:
        return None

    annotated = strict_gold(corpus, question)
    fact_kinds = fact_kinds if fact_kinds is not None else passage_fact_kinds(corpus)
    gold_kinds = {corpus.facts[f].kind for f in question.gold_facts}
    gold_stores = {corpus.passages[p].store for p in gold if p in corpus.passages}
    q_entities = set(question.entity_ids)

    row = Mined(
        question_id=question.question_id,
        family=question.family,
        text=question.text,
        positives=sorted(gold),
        negatives=[],
        negative_ranks=[],
        candidates=len(ranked),
        dropped_annotated=0,
    )

    for rank, pid in enumerate(ranked, start=1):
        if pid in annotated:
            row.dropped_annotated += 1
            continue
        # What a miner without the fact table would have kept, in the same slots, before the
        # filter runs. Tracked in the same pass so the two miners can never diverge in anything
        # but the filter itself.
        if len(row.naive_batch) < per_question:
            row.naive_batch.append(pid)
            if pid in gold:
                row.naive_false.append(pid)
        if pid in gold:
            # Carries a gold fact, but is not the passage an annotator would have marked up.
            # Without the fact table this is indistinguishable from a hard negative — it is the
            # right answer stated in the wrong document.
            row.false_negatives.append(pid)
            continue
        row.available += 1
        # The cap truncates what training sees; the scan does NOT stop, because the pool rate is a
        # property of the candidate list and stopping early at the cap would measure it over a
        # prefix whose length depends on how many negatives happened to rank first.
        if len(row.negatives) < per_question:
            row.negatives.append(pid)
            row.negative_ranks.append(rank)
            passage = corpus.passages.get(pid)
            if passage is not None:
                row.shares_entity += bool(q_entities & set(passage.entity_ids))
                row.same_store += passage.store in gold_stores
            row.same_kind += bool(fact_kinds.get(pid, set()) & gold_kinds)

    return row
