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

THE DENOMINATOR — the first version of this script got it wrong and reported 1.6%
--------------------------------------------------------------------------------
"The fraction dropped as false negatives" has two candidate denominators, and they differ by 3x
on this corpus:

  pool   every candidate the retriever returned (50/question, ~48 after the labelled-gold drop).
         26,834 candidates, 417 false negatives, **1.6%**.
  batch  the 8-16 slots per question that a miner actually keeps and training actually consumes.
         8,864 slots, and almost every one of those 417 lands inside them.

The pool rate is the wrong number, and wrong in a way that flatters the naive miner. False
negatives are restatements of the answer, so they are *genuinely relevant* and the retriever ranks
them near the top; the candidates further down the pool are the ones no miner would have used. A
rate averaged over all 50 dilutes the harm with slots that were never at risk. The harm is what
enters the loss function, so the denominator is what enters the loss function.

Both are reported. `batch` is the headline because it answers the question the number is for —
"what fraction of the negatives I would have trained on were actually right answers" — and `pool`
is kept beside it because the gap between them is itself the reason a naive miner's false
negatives concentrate exactly where they do the most damage.

WHAT THE PER-FAMILY COLUMN SHOWS, AND WHY FOUR FAMILIES ARE EXACTLY ZERO
-----------------------------------------------------------------------
`multi_hop_dependency`, `policy_constraint`, `synthesis` and `temporal_change` come out at 0.0%,
and that is correct rather than broken. Their answers are built from `change`, `action_item`,
`dependency` and `policy_clause` facts, every one of which the generator states in exactly one
passage (`results/corpus_hash.json`, `by_fact_kind`). Where a fact is stated once, the strict and
the fact-expanded gold sets are identical, so there is nothing for the filter to catch and no
false negative can exist. The rate is non-zero on exactly the three families whose facts are
restated across stores — which is the same three families the Part 3 relevance attack found its
discard rate on, arrived at from the other direction, with no shared code but the fact table.

So the spec's 10-30% is a per-family property here, not a corpus-wide constant, and the band is
checked against the families where the pitfall can occur at all. A corpus-wide average would be
an average over how many families happen to restate their facts.

Usage
-----
    python -m scripts.mine_negatives
    python -m scripts.mine_negatives --limit 40      # smoke run, writes nothing
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.index import Index, config_for
from scripts.attack_relevance import strict_gold
from xrecall_bench import questions
from xrecall_bench.corpus import Corpus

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


def run(corpus, qs: list, retriever, *, depth: int = DEPTH,
        per_question: int = PER_QUESTION, min_per_question: int = MIN_PER_QUESTION) -> dict:
    """Mine every answerable question in `qs`. Returns the rows and the report over them."""
    fact_kinds = passage_fact_kinds(corpus)
    rows: list[Mined] = []
    excluded: dict[str, int] = {}

    for q in qs:
        gold = corpus.relevant_passages(q)
        if not gold:
            excluded[q.family] = excluded.get(q.family, 0) + 1
            continue
        ranked = retriever.search(q.text, depth)
        row = mine_one(corpus, q, ranked, per_question=per_question, fact_kinds=fact_kinds)
        if row is not None:
            rows.append(row)

    per_family: dict[str, dict] = {}
    for row in rows:
        acc = per_family.setdefault(row.family, {
            "n": 0, "candidates": 0, "survivors": 0, "false_negatives": 0, "annotated": 0,
            "negatives": 0, "available": 0, "below_min": 0, "empty": 0,
            "naive_batch": 0, "naive_false": 0,
            "shares_entity": 0, "same_kind": 0, "same_store": 0, "rank_sum": 0,
            "positives": 0,
        })
        acc["n"] += 1
        acc["candidates"] += row.candidates
        acc["survivors"] += row.survivors
        acc["false_negatives"] += len(row.false_negatives)
        acc["annotated"] += row.dropped_annotated
        acc["negatives"] += len(row.negatives)
        acc["available"] += row.available
        acc["below_min"] += len(row.negatives) < min_per_question
        acc["empty"] += not row.negatives
        acc["naive_batch"] += len(row.naive_batch)
        acc["naive_false"] += len(row.naive_false)
        acc["shares_entity"] += row.shares_entity
        acc["same_kind"] += row.same_kind
        acc["same_store"] += row.same_store
        acc["rank_sum"] += sum(row.negative_ranks)
        acc["positives"] += len(row.positives)

    report: dict[str, dict] = {}
    for family, acc in sorted(per_family.items()):
        n, kept = acc["n"], acc["negatives"]
        report[family] = {
            "questions": n,
            "gold_size_mean": round(acc["positives"] / n, 2),
            "candidates_mean": round(acc["candidates"] / n, 2),
            "dropped_annotated_mean": round(acc["annotated"] / n, 2),
            "false_negatives_mean": round(acc["false_negatives"] / n, 2),
            # THE number. Of the negatives a miner without provenance would have TRAINED ON, the
            # share that carry a gold fact — the harm, measured where the harm happens.
            "false_negative_rate_batch": round(acc["naive_false"] / acc["naive_batch"], 4)
            if acc["naive_batch"] else 0.0,
            # The same count over every candidate retrieved. Reported for the contrast: it is the
            # number the obvious denominator gives, and it is 3x smaller.
            "false_negative_rate_pool": round(acc["false_negatives"] / acc["survivors"], 4)
            if acc["survivors"] else 0.0,
            "negatives_mean": round(kept / n, 2),
            "available_mean": round(acc["available"] / n, 2),
            "below_min_pct": round(100 * acc["below_min"] / n, 1),
            "no_negatives": acc["empty"],
            # Hardness of what training actually sees. Random negatives would score near zero on
            # all three, and a fine-tune against those measures nothing BM25 did not already do.
            "shares_entity_pct": round(100 * acc["shares_entity"] / kept, 1) if kept else 0.0,
            "same_kind_pct": round(100 * acc["same_kind"] / kept, 1) if kept else 0.0,
            "same_store_pct": round(100 * acc["same_store"] / kept, 1) if kept else 0.0,
            "negative_rank_mean": round(acc["rank_sum"] / kept, 1) if kept else 0.0,
        }

    survivors = sum(a["survivors"] for a in per_family.values())
    false_negatives = sum(a["false_negatives"] for a in per_family.values())
    naive_batch = sum(a["naive_batch"] for a in per_family.values())
    naive_false = sum(a["naive_false"] for a in per_family.values())
    kept_total = sum(a["negatives"] for a in per_family.values())
    below = sum(a["below_min"] for a in per_family.values())

    batch_rates = {f: r["false_negative_rate_batch"] for f, r in report.items()}
    # Families where a false negative can exist at all: their facts are restated, so the strict and
    # fact-expanded gold sets differ. Where a fact is stated once the two are identical and 0.0% is
    # arithmetic, not a measurement — averaging those in would report a property of the family mix.
    affected = sorted(f for f, r in report.items() if r["false_negative_rate_pool"] > 0)
    affected_rates = [batch_rates[f] for f in affected]

    overall = {
        "questions_mined": len(rows),
        "excluded_empty_gold": excluded,
        "negatives_written": kept_total,
        "pairs_available": sum(len(r.positives) * bool(r.negatives) for r in rows),
        "candidate_depth": depth,
        "per_question_cap": per_question,
        "min_per_question": min_per_question,
        # Pooled over slots, not averaged over families: this is a rate over training slots, and
        # the per-family column below is where the unevenness is read.
        "false_negative_rate_batch": round(naive_false / naive_batch, 4) if naive_batch else 0.0,
        "false_negative_rate_pool": round(false_negatives / survivors, 4) if survivors else 0.0,
        "naive_batch_slots": naive_batch,
        "naive_false_total": naive_false,
        "false_negatives_total": false_negatives,
        "survivors_total": survivors,
        # The families that restate their facts, and the rate over just those. This is what the
        # spec's 10-30% is about.
        "affected_families": affected,
        "unaffected_families": sorted(set(report) - set(affected)),
        "affected_rate_mean": round(sum(affected_rates) / len(affected_rates), 4)
        if affected_rates else 0.0,
        "affected_rate_min": round(min(affected_rates), 4) if affected_rates else 0.0,
        "affected_rate_max": round(max(affected_rates), 4) if affected_rates else 0.0,
        # The same shape as the Part 3 discard rate, and it lands on the same three families.
        "false_negative_rate_spread": round(max(batch_rates.values()) - min(batch_rates.values()), 4)
        if batch_rates else 0.0,
        "fill_rate": round(1 - below / len(rows), 4) if rows else 0.0,
        "retriever": MINING_CONFIG,
        "split": SPLIT,
        "corpus_hash": corpus.hash(),
        "chunking_hash": corpus.chunking_hash(),
        "chunking": corpus.chunking,
    }
    verdicts = {
        "filter_removed_real_false_negatives":
            overall["false_negative_rate_batch"] >= MIN_FALSE_NEGATIVE_RATE,
        "questions_are_deep_enough_to_train_on": overall["fill_rate"] >= MIN_FILL_RATE,
        "affected_families_inside_the_expected_band":
            bool(affected_rates)
            and EXPECTED_BAND[0] <= overall["affected_rate_mean"] <= EXPECTED_BAND[1],
    }
    return {"rows": rows, "per_family": report, "overall": overall, "verdicts": verdicts}


CSV_COLUMNS = (
    "split", "family", "questions", "gold_size_mean",
    "candidates_mean", "dropped_annotated_mean", "false_negatives_mean",
    "false_negative_rate_batch", "false_negative_rate_pool",
    "negatives_mean", "available_mean", "below_min_pct", "no_negatives",
    "shares_entity_pct", "same_kind_pct", "same_store_pct", "negative_rank_mean",
    "retriever", "candidate_depth", "per_question_cap",
    "corpus_hash", "chunking_hash",
)


def _csv_rows(result: dict) -> list[dict]:
    o = result["overall"]
    shared = {
        "split": SPLIT,
        "retriever": o["retriever"],
        "candidate_depth": o["candidate_depth"],
        "per_question_cap": o["per_question_cap"],
        "corpus_hash": o["corpus_hash"],
        "chunking_hash": o["chunking_hash"],
    }
    rows = [{**shared, "family": family, **row} for family, row in result["per_family"].items()]
    rows.append({
        **shared,
        "family": "pooled",
        "questions": o["questions_mined"],
        "false_negative_rate_batch": o["false_negative_rate_batch"],
        "false_negative_rate_pool": o["false_negative_rate_pool"],
    })
    rows.append({
        **shared,
        "family": "affected_mean",
        "questions": len(o["affected_families"]),
        "false_negative_rate_batch": o["affected_rate_mean"],
    })
    return rows


def _markdown(result: dict) -> str:
    o = result["overall"]
    lines = [
        "# Hard-negative mining (Part 5)",
        "",
        (f"`{o['retriever']}` top-{o['candidate_depth']} over the **{o['split']}** cohort, "
         f"{o['questions_mined']} questions, {o['per_question_cap']} negatives each."),
        "",
        ("| Family | gold | labelled drop | false neg /q | **batch rate** | pool rate | kept | "
         "thin | entity | kind | store | rank |"),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family, r in result["per_family"].items():
        lines.append(
            f"| `{family}` | {r['gold_size_mean']} | {r['dropped_annotated_mean']} | "
            f"{r['false_negatives_mean']} | **{r['false_negative_rate_batch']:.1%}** | "
            f"{r['false_negative_rate_pool']:.1%} | {r['negatives_mean']} | "
            f"{r['below_min_pct']:.0f}% | {r['shares_entity_pct']:.0f}% | "
            f"{r['same_kind_pct']:.0f}% | {r['same_store_pct']:.0f}% | "
            f"{r['negative_rank_mean']} |"
        )
    lines += [
        "",
        "**batch rate** — of the negatives a miner without the fact table would have *trained on*",
        f"({o['per_question_cap']} per question), the share that carry a gold fact. **pool rate** —",
        "the same count over every candidate retrieved. The batch rate is the headline because the",
        "harm happens in the loss function, and false negatives are restatements of the answer, so",
        "the retriever ranks them high and they land in the slots a miner keeps. Averaging over the",
        "whole pool dilutes the harm with slots that were never at risk.",
        "",
        "**labelled drop** = passages a label file would have caught on its own. **thin** = questions",
        f"left under {o['min_per_question']} negatives. **entity / kind / store** = share of the kept",
        "negatives that name a question entity / carry a gold fact's kind / come from a store the",
        "gold set also lives in — the hardness of what training will actually see.",
        "",
        (f"- Pooled batch rate **{o['false_negative_rate_batch']:.1%}** "
         f"({o['naive_false_total']} of {o['naive_batch_slots']} training slots) against a pool "
         f"rate of {o['false_negative_rate_pool']:.1%} "
         f"({o['false_negatives_total']} of {o['survivors_total']} candidates) — the same "
         "numerator, 3x apart."),
        (f"- On the families that restate their facts ({', '.join(o['affected_families'])}): "
         f"**{o['affected_rate_mean']:.1%}** mean, {o['affected_rate_min']:.1%} to "
         f"{o['affected_rate_max']:.1%}."),
        (f"- Exactly 0.0% on {', '.join(o['unaffected_families'])}: every fact behind those answers "
         "is stated in one passage, so the strict and fact-expanded gold sets are identical and no "
         "false negative can exist. Arithmetic, not a measurement — which is why the band is "
         "checked against the affected families and not the corpus."),
        (f"- {o['negatives_written']} negatives kept, fill rate {o['fill_rate']:.1%} at a "
         f"{o['min_per_question']}-negative floor; {o['pairs_available']} (query, positive) pairs "
         "available."),
    ]
    if o["excluded_empty_gold"]:
        excluded = ", ".join(f"{f}: {n}" for f, n in sorted(o["excluded_empty_gold"].items()))
        lines.append(
            f"- Excluded for having no gold fact to pair against: {excluded}. Family 8 is "
            "abstention training data, not contrastive training data."
        )
    lines += [
        "",
        "The three affected families are the same three the Part 3 relevance attack found its",
        "discard rate on (`results/relevance_attack.md`), reached from the other direction and",
        "sharing no code but the fact table.",
        "",
        "## Verdicts",
        "",
    ]
    for name, ok in result["verdicts"].items():
        lines.append(f"- {'PASS' if ok else 'FAIL'} — `{name}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("WHAT STEPS")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--depth", type=int, default=DEPTH)
    ap.add_argument("--per-question", type=int, default=PER_QUESTION)
    ap.add_argument("--min-per-question", type=int, default=MIN_PER_QUESTION)
    ap.add_argument("--out", default="data/negatives.jsonl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--limit", type=int,
                    help="mine only the first N questions; prints, writes nothing")
    args = ap.parse_args()

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    qs = questions.split_by_entity_cohort(all_qs, seed=args.seed)[SPLIT]
    if args.limit:
        qs = qs[:args.limit]

    print(f"corpus     {args.corpus}  hash {corpus.hash()[:12]}  chunking {corpus.chunking}")
    print(f"split      {SPLIT}: {len(qs)} questions")

    index = Index(corpus, config_for(MINING_CONFIG, corpus.chunking))
    print(f"retriever  {MINING_CONFIG} {json.dumps(index.describe(), sort_keys=True)}")

    result = run(corpus, qs, index, depth=args.depth, per_question=args.per_question,
                 min_per_question=args.min_per_question)
    print()
    print(_markdown(result))

    if args.limit:
        print("--limit set: nothing written.", file=sys.stderr)
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for row in result["rows"]:
                fh.write(json.dumps(row.to_json(), sort_keys=True) + "\n")

        # Provenance sidecar, and it is load-bearing rather than documentation: a chunking change
        # re-projects every fact's passage ids, so negatives mined under one layout are labels for
        # a corpus that no longer exists (pitfall 5). train_embed.py asserts these two hashes
        # against the corpus it loads and refuses to train if they moved.
        meta_path = out_path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps({**result["overall"], "verdicts": result["verdicts"]}, indent=2) + "\n",
            encoding="utf-8",
        )

        results_dir = Path(args.results)
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / "negatives.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(_csv_rows(result))
        (results_dir / "negatives.md").write_text(_markdown(result), encoding="utf-8")
        print(f"written    {out_path}, {meta_path}, {csv_path}, {results_dir / 'negatives.md'}")

    failed = [name for name, ok in result["verdicts"].items() if not ok]
    blocking = [f for f in failed if f != "affected_families_inside_the_expected_band"]
    if "affected_families_inside_the_expected_band" in failed:
        lo, hi = EXPECTED_BAND
        print(
            f"\nNOTE: the affected families average "
            f"{result['overall']['affected_rate_mean']:.1%}, outside the {lo:.0%}-{hi:.0%} band the "
            "spec says to expect.\nThat is a property of how densely this corpus restates facts, "
            "which the Part 3 attack already\nmeasured and gated — report the number, do not tune "
            "it.",
            file=sys.stderr,
        )
    if blocking:
        print(f"\nMINING FAILED: {blocking}", file=sys.stderr)
        if "filter_removed_real_false_negatives" in blocking:
            print(
                "The fact-level filter removed almost nothing, so these negatives are the same "
                "ones a\nnaive miner would have produced and the project cannot claim provenance "
                "bought anything.\nCheck that Corpus.relevant_passages is expanding through the "
                "fact table before training.",
                file=sys.stderr,
            )
        if "questions_are_deep_enough_to_train_on" in blocking:
            print(
                f"Too many questions came out under {args.min_per_question} negatives. Raise "
                "--depth; a training\nset padded with thin questions weights the loss toward "
                "whichever questions happened to\nretrieve deeply.",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
