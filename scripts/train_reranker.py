"""Part 6 — distil a cross-encoder from the teacher's listwise judgments.

A 4-6 layer MiniLM-class model (`retrieval.rerank.BASE_CROSS_ENCODER`) trained on
`data/teacher_judgments.jsonl`, reranking the top-50 from the fine-tuned bi-encoder down to
top-10. Evaluated on the ENTITY-DISJOINT test cohort, because evaluating a reranker on the
negatives it trained on is silent and inflates everything (pitfall 3).

WHAT IS IN THIS FILE TODAY, AND WHY IT STOPS HERE
------------------------------------------------
The training set. `--pairs-only` turns the judgments into weighted pairs, reports what they
contain, and writes results/rerank_pairs.{csv,md}; without it the script refuses to run and says
the loop is not written yet, rather than training something and calling it the reranker.

The split is deliberate. Every decision below changes what the model learns, none of them needs a
GPU or a collected judgment to test, and all of them are the kind of thing that produces a
plausible number when wrong. The loop is the easy half.

THE PAIRS COME FROM THE TEACHER'S ORDER, NOT FROM THE GOLD
----------------------------------------------------------
For each judged query the teacher returned an ordering of the 20 retrieved passages. Every
(higher, lower) pair in that ordering becomes a training pair. The gold set is NOT consulted to
decide which pairs to keep.

That is what makes this distillation, and it has an uncomfortable consequence worth stating
plainly: where the teacher put a non-gold passage above a gold one, the pair is kept and the
model is trained on the teacher's mistake. Filtering those pairs would be very easy, would
improve every number in this file, and would quietly convert a distilled reranker into a
gold-supervised one while the README still called it distilled. It would also make the whole
agreement gate pointless — the gate exists precisely so that gold overrules the teacher ONCE,
before any money is spent, rather than silently on every pair afterwards.

So gold inversions are counted, reported per family, and trained on. If that fraction is high,
the answer is a better teacher, not a filter.

THE WEIGHT IS HOW MUCH SWAPPING THE PAIR WOULD MOVE nDCG@10
-----------------------------------------------------------
An LLM's ordering of 20 passages is not uniformly trustworthy: positions 1-3 are a real judgment,
positions 14-15 are close to arbitrary. Treating all 190 pairs as equally important trains mostly
on the arbitrary part.

Every pair is therefore weighted by `|discount(rank_high) - discount(rank_low)|`, taken from
`metrics.discount` — the same position discount `ndcg_at_k` uses, imported rather than rewritten,
so the loss optimises the quantity the ablation table reports. Two things follow for free:

  - Deep pairs weigh almost nothing. Adjacent pairs run 0.369 at (1,2) down to 0.012 at (9,10).
  - Pairs sitting ENTIRELY below rank 10 weigh exactly zero and are dropped, because they cannot
    move nDCG@10 at all. That removes 45 of the 190 pairs per query and it is a real cutoff, not
    a threshold picked to prune: at depth 20 and k=10, 145 pairs survive and 71% of the total
    weight involves a top-5 rank.

The one surprise is the boundary pair (10,11), which weighs 0.289 — more than (2,3) at 0.131.
That is correct and it is the reranker's actual job: swapping those two decides whether a passage
is inside the measured window at all.

LambdaRank's weight is |Δdiscount| times |gain_high - gain_low|. A listwise ordering carries no
graded gain, so that factor is 1 for every pair by construction. Which is the cost of having
chosen listwise collection, and it is recorded here rather than left as a gap in the maths.

WHAT IS DROPPED, AND COUNTED
----------------------------
  - Malformed judgments (`ranked: null`). The collector records the model's failure to produce an
    ordering rather than raising; a record with no ordering has no pairs in it.
  - Duplicate question ids. The judgment file is append-only and resume-keyed, so a re-run should
    never produce two records for one query — but if it did, the later record wins and the count
    is reported, exactly as `collect_judgments.read_done` resolves it.
  - Pairs of passages whose text is IDENTICAL after whitespace normalisation. This corpus restates
    boilerplate across sibling runbooks on purpose, and at the frozen chunking 9 groups (18
    passages) come out byte-identical. Asking a cross-encoder to score the same string differently
    for the same query is not a hard example, it is an unsatisfiable constraint, and its gradient
    is noise pointed at whichever id the teacher happened to see first.
  - Pairs below the metric, as above.

Every one of those is a line in the report. A pipeline that drops rows without saying how many is
indistinguishable from one that had fewer rows to begin with.

THE HOLDOUT IS BY QUESTION, NOT BY PAIR
---------------------------------------
A 10% holdout of PAIRS would put pairs from the same query on both sides of the split — the same
20 passages, the same ordering — and the pairwise accuracy it reported would be near-perfect and
meaningless. The split is therefore over question ids, hashed with sha256 so it is stable across
runs and machines (Python's `hash` is salted per process; a holdout that moves between runs is a
holdout that has already leaked).

What that holdout measures is DISTILLATION FIDELITY: does the student reproduce the teacher's
ordering on queries it did not train on. It is not a generalisation number — every judged query
comes from the train cohort, so the holdout shares entities with training. Generalisation is dev
nDCG@10 on the entity-disjoint cohort, through `eval.run_eval.evaluate`, and that is what
promotes a checkpoint. Both go in the report because they answer different questions and either
one alone is misleading.

THE NUMBER THAT SAYS WHETHER ANY OF THIS CAN WORK
-------------------------------------------------
`reordering_weight_fraction`: the share of pair weight where the teacher disagreed with the
retriever's own order. If the teacher merely re-emitted the ranking it was shown, then every pair
agrees with the bi-encoder, the best possible student reproduces the bi-encoder, and `plus_rerank`
is guaranteed to be a flat row in the ablation table — before a single step of training. The
collector already gates on whole-list echoing; this is the same question asked of the pairs that
will actually carry gradient, which is where it matters.

Usage
-----
python -m scripts.train_reranker --pairs-only
python -m scripts.train_reranker --pairs-only --judgments data/teacher_judgments.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.rerank import BASE_CROSS_ENCODER, FT_RERANK_MODEL  # noqa: F401 — used by the loop
from xrecall_bench import metrics, questions
from xrecall_bench.corpus import Corpus

JUDGMENTS_PATH = "data/teacher_judgments.jsonl"

# The metric the pair weights are aligned to, and the one the ablation table reports.
NDCG_K = 10

# Selection happens on dev, once, and never on test (pitfall 13). Same constants as the
# bi-encoder trainer, for the same reason.
SELECTION_SPLIT = "dev"
SELECTION_METRIC = "ndcg@10"

# Distillation-fidelity holdout, split over question ids. Small on purpose: it is a diagnostic,
# not the promotion signal, and every query spent on it is a query the student does not see.
HOLDOUT_FRACTION = 0.10

# ── the gates ───────────────────────────────────────────────────────────────────────────────────
# Fewer training queries than this and the pairs are a smoke test rather than a training set —
# the count is what the loss sees varied instances of, and 145 pairs from one query are 145 views
# of a single ordering.
MIN_TRAIN_QUERIES = 200

# A judgment file where more than this fraction failed to parse says the prompt or the model is
# wrong, and the surviving records are a biased sample of the easy queries.
MAX_MALFORMED_RATE = 0.05

# The floor on reordering weight. This one is a judgment call and is labelled as such in the
# report: there is no principled value, only the observation that at 0.0 the ceiling on
# `plus_rerank` is provably a flat row, and that a teacher agreeing with the retriever on ~90% of
# the weight leaves very little for a distilled student to recover.
MIN_REORDERING_WEIGHT_FRACTION = 0.15


class JudgmentDrift(RuntimeError):
    """The judgments were collected against a different corpus, questions or chunking.

    Raised rather than skipped. The judgment file stores question ids and passage ids, both of
    which are only meaningful against the corpus that produced them; a regenerated corpus, a
    different seed or a re-chunked layout renumbers them. Skipping the records that no longer
    resolve would train on whatever fraction happened to survive and report a query count that
    looked merely disappointing.
    """


@dataclass(frozen=True)
class RankPair:
    """One (higher, lower) pair from the teacher's ordering, with its weight and its provenance.

    `reorders_retriever` and `inverts_gold` are carried per pair rather than recomputed at report
    time so that the training set and the report are describing the same objects — and so a later
    experiment can slice the loss by them without re-deriving anything.
    """

    question_id: str
    family: str
    query: str
    high: str                 # passage id the teacher ranked above
    low: str                  # ... and below
    rank_high: int            # 1-based, in the teacher's ordering
    rank_low: int
    weight: float
    reorders_retriever: bool  # the retriever had these two the other way round
    inverts_gold: bool        # the teacher put a non-gold passage above a gold one


def swap_weight(rank_high: int, rank_low: int, k: int = NDCG_K) -> float:
    """How much nDCG@k would move if these two positions were swapped.

    One line, and it is the whole weighting scheme. `metrics.discount` is imported for it so that
    this file has no discount of its own — see that function's docstring.
    """
    return abs(metrics.discount(rank_high, k) - metrics.discount(rank_low, k))


def _normalized(text: str) -> str:
    """Whitespace-collapsed text, for the identical-passage check only.

    Deliberately not a fuzzy match. Near-duplicate passages are the point of family 2 and the
    hardest thing the reranker has to do — a similarity threshold here would delete exactly the
    pairs worth training on. Only genuinely identical strings are unsatisfiable.
    """
    return " ".join(text.split())


def load_judgments(path: str | Path) -> tuple[list[dict], dict]:
    """Read the judgment file, keeping the well-formed records. Returns (records, counts)."""
    stats = Counter()
    latest: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        stats["records"] += 1
        if record.get("method") != "listwise":
            # A pointwise collection needs a different pair builder — grades, a threshold, and an
            # argument for the threshold. Reading it with this one would silently treat the
            # grades' order as an ordering.
            raise ValueError(
                f"{path} contains a {record.get('method')!r} judgment for "
                f"{record.get('question_id')!r}; this builder reads listwise orderings only."
            )
        if record["question_id"] in latest:
            stats["duplicate_question_ids"] += 1
        if record.get("ranked") is None:
            stats["malformed"] += 1
            latest.pop(record["question_id"], None)
            continue
        latest[record["question_id"]] = record
    stats["usable"] = len(latest)
    return list(latest.values()), dict(stats)


def pairs_for(record: dict, *, query: str, text_of,
              gold: set[str]) -> tuple[list[RankPair], Counter]:
    """Every weighted pair in one judgment. Returns (pairs, drop counts)."""
    ranked: list[str] = record["ranked"]
    retriever_rank = {pid: i for i, pid in enumerate(record["retrieved"])}
    drops: Counter = Counter()
    pairs: list[RankPair] = []

    for i, j in itertools.combinations(range(len(ranked)), 2):
        high, low = ranked[i], ranked[j]
        weight = swap_weight(i + 1, j + 1)
        if weight == 0.0:
            drops["below_the_metric"] += 1
            continue
        if _normalized(text_of(high)) == _normalized(text_of(low)):
            drops["identical_text"] += 1
            continue
        # A pid the retriever never returned cannot be compared to its order. It also cannot
        # happen — `ranked` is a permutation of `presented`, which is a permutation of
        # `retrieved` — so a KeyError here would be a collector bug and should be loud.
        pairs.append(RankPair(
            question_id=record["question_id"],
            family=record["family"],
            query=query,
            high=high,
            low=low,
            rank_high=i + 1,
            rank_low=j + 1,
            weight=weight,
            reorders_retriever=retriever_rank[high] > retriever_rank[low],
            inverts_gold=(high not in gold and low in gold),
        ))
    return pairs, drops


def build_pairs(records: list[dict], corpus, by_id: dict) -> tuple[list[RankPair], dict]:
    """Turn every judgment into weighted pairs, against the corpus that produced them."""
    missing_questions = sorted({r["question_id"] for r in records if r["question_id"] not in by_id})
    if missing_questions:
        raise JudgmentDrift(
            f"{len(missing_questions)} of {len(records)} judgments name questions this corpus and "
            f"seed do not generate (first: {missing_questions[0]}). The judgments were collected "
            f"against a different corpus, a different seed or a different chunking. Re-run "
            f"`make judgments` against this corpus, or score the one they were collected on."
        )

    drops: Counter = Counter()
    pairs: list[RankPair] = []
    depths: Counter = Counter()
    for record in records:
        question = by_id[record["question_id"]]
        unknown = [pid for pid in record["ranked"] if pid not in corpus.passages]
        if unknown:
            raise JudgmentDrift(
                f"judgment {record['question_id']} ranks {len(unknown)} passage ids this corpus "
                f"does not contain (first: {unknown[0]}). Passage ids are a function of the "
                f"chunking; these judgments belong to a different layout."
            )
        depths[len(record["ranked"])] += 1
        got, dropped = pairs_for(
            record,
            query=question.text,
            text_of=lambda pid: corpus.passages[pid].text,
            gold=corpus.relevant_passages(question),
        )
        pairs.extend(got)
        drops.update(dropped)
    return pairs, {"drops": dict(drops), "depths": dict(depths)}


def _bucket(question_id: str, seed: int) -> float:
    """Stable [0, 1) bucket for a question id. sha256, not `hash` — see the module docstring."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def holdout_split(pairs: list[RankPair], *, fraction: float = HOLDOUT_FRACTION,
                  seed: int = 1) -> tuple[list[RankPair], list[RankPair]]:
    """Split by question id, never by pair. Returns (train, holdout)."""
    held = {p.question_id for p in pairs if _bucket(p.question_id, seed) < fraction}
    train = [p for p in pairs if p.question_id not in held]
    holdout = [p for p in pairs if p.question_id in held]
    if {p.question_id for p in train} & {p.question_id for p in holdout}:
        # Unreachable by construction; asserted because the whole holdout is worthless if it
        # ever stops being true, and nothing downstream would notice.
        raise RuntimeError("holdout shares a question with training")
    return train, holdout


def _slice(pairs: list[RankPair]) -> dict:
    """The stats that describe one set of pairs. Weighted and unweighted, always both.

    Unweighted answers "how many pairs look like this", weighted answers "how much gradient does
    that account for" — and with weights spanning 0.004 to 1.0 they can differ by a lot. Quoting
    only the first would describe a training set the loss does not see.
    """
    if not pairs:
        return {"pairs": 0, "queries": 0, "weight": 0.0, "reordering": 0.0,
                "reordering_weight_fraction": 0.0, "gold_inversion": 0.0,
                "gold_inversion_weight_fraction": 0.0, "pairs_per_query": 0.0}
    total = sum(p.weight for p in pairs)
    reordering = sum(p.weight for p in pairs if p.reorders_retriever)
    inverting = sum(p.weight for p in pairs if p.inverts_gold)
    per_query = Counter(p.question_id for p in pairs)
    return {
        "pairs": len(pairs),
        "queries": len(per_query),
        "weight": round(total, 3),
        "reordering": round(sum(p.reorders_retriever for p in pairs) / len(pairs), 4),
        "reordering_weight_fraction": round(reordering / total, 4) if total else 0.0,
        "gold_inversion": round(sum(p.inverts_gold for p in pairs) / len(pairs), 4),
        "gold_inversion_weight_fraction": round(inverting / total, 4) if total else 0.0,
        "pairs_per_query": round(statistics.fmean(per_query.values()), 1),
    }


def summarize(records: list[dict], pairs: list[RankPair], load_stats: dict,
              build_stats: dict, *, seed: int = 1) -> dict:
    """Everything the report and the gates need, computed once."""
    train, holdout = holdout_split(pairs, seed=seed)
    by_family: dict[str, list[RankPair]] = defaultdict(list)
    for pair in pairs:
        by_family[pair.family].append(pair)

    considered = load_stats.get("records", 0)
    return {
        **load_stats,
        "malformed_rate": (round(load_stats.get("malformed", 0) / considered, 4)
                           if considered else 0.0),
        "echoed_retriever_order": sum(bool(r.get("echoed_retriever_order")) for r in records),
        "drops": build_stats["drops"],
        "depths": build_stats["depths"],
        "all": _slice(pairs),
        "train": _slice(train),
        "holdout": _slice(holdout),
        "families": {family: _slice(rows) for family, rows in sorted(by_family.items())},
    }


def verdicts(stats: dict) -> dict[str, bool]:
    """The gates. Named as claims, so a False reads as the claim being false."""
    return {
        "enough_training_queries": stats["train"]["queries"] >= MIN_TRAIN_QUERIES,
        "judgments_mostly_parsed": stats["malformed_rate"] <= MAX_MALFORMED_RATE,
        "pairs_reorder_the_retriever":
            stats["all"]["reordering_weight_fraction"] >= MIN_REORDERING_WEIGHT_FRACTION,
        "holdout_is_populated": stats["holdout"]["queries"] > 0,
    }


CSV_COLUMNS = (
    "scope", "pairs", "queries", "pairs_per_query", "weight", "reordering",
    "reordering_weight_fraction", "gold_inversion", "gold_inversion_weight_fraction",
)


def _csv_rows(stats: dict) -> list[dict]:
    rows = [{"scope": scope, **stats[scope]} for scope in ("all", "train", "holdout")]
    rows += [{"scope": f"family:{family}", **slice_}
             for family, slice_ in stats["families"].items()]
    return rows


def _markdown(stats: dict, shared: dict, checks: dict[str, bool]) -> str:
    out = ["# Reranker training pairs", ""]
    out.append(f"- judgments: `{shared['judgments']}`, {stats.get('records', 0)} records, "
               f"{stats.get('usable', 0)} usable")
    out.append(f"- corpus `{shared['corpus_hash'][:12]}` chunking `{shared['chunking']}`")
    out.append(f"- malformed: {stats.get('malformed', 0)} ({stats['malformed_rate']:.1%}), "
               f"duplicate ids: {stats.get('duplicate_question_ids', 0)}, "
               f"whole-list echoes of the retriever: {stats['echoed_retriever_order']}")
    out.append(f"- retrieved depths seen: {stats['depths']}")
    out.append(f"- pairs dropped: {stats['drops'] or 'none'} "
               f"(`below_the_metric` = both ranks past {NDCG_K}, so nDCG@{NDCG_K} cannot move)")
    out.append("")
    out.append("| scope | pairs | queries | pairs/query | weight | reorders retriever "
               "(count / weight) | inverts gold (count / weight) |")
    out.append("|---|---|---|---|---|---|---|")
    for row in _csv_rows(stats):
        out.append(
            f"| {row['scope']} | {row['pairs']} | {row['queries']} | {row['pairs_per_query']} | "
            f"{row['weight']} | {row['reordering']:.1%} / {row['reordering_weight_fraction']:.1%} "
            f"| {row['gold_inversion']:.1%} / {row['gold_inversion_weight_fraction']:.1%} |"
        )
    out.append("")
    out.append("Gold inversions are trained on, not filtered — see the module docstring. The "
               "reordering floor is a judgment call, not a derived threshold; at 0.0 the ceiling "
               "on `plus_rerank` is provably a flat ablation row.")
    out.append("")
    for name, ok in checks.items():
        out.append(f"- {'PASS' if ok else 'FAIL'}  {name}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("WHAT IS IN THIS FILE")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--judgments", default=JUDGMENTS_PATH)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pairs-only", action="store_true",
                    help="build the training pairs and report them; train nothing")
    args = ap.parse_args()

    if not args.pairs_only:
        print("The training loop is not written yet — this file currently builds and reports the "
              "training set only. Run with --pairs-only.\nRunning a partial trainer under "
              "`make distill-rerank` would put a `plus_rerank` row in the ablation table that "
              "claims a distilled reranker exists.", file=sys.stderr)
        return 4

    path = Path(args.judgments)
    if not path.exists():
        print(f"no judgments at {path}. Run `make judgments` first — and its gold-agreement gate "
              f"before that.", file=sys.stderr)
        return 1

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    by_id = {q.question_id: q for q in all_qs}

    records, load_stats = load_judgments(path)
    if not records:
        print(f"{path} has {load_stats.get('records', 0)} records and none usable.",
              file=sys.stderr)
        return 1

    pairs, build_stats = build_pairs(records, corpus, by_id)
    stats = summarize(records, pairs, load_stats, build_stats, seed=args.seed)
    checks = verdicts(stats)
    shared = {
        "judgments": str(path),
        "corpus_hash": corpus.hash(),
        "chunking": json.dumps(corpus.chunking, sort_keys=True),
    }
    report = _markdown(stats, shared, checks)
    print(report)

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    with (results / "rerank_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_csv_rows(stats))
    (results / "rerank_pairs.md").write_text(report, encoding="utf-8")
    print(f"\nwritten    {results / 'rerank_pairs.csv'}, {results / 'rerank_pairs.md'}")

    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print(f"\nFAIL: {', '.join(failed)}", file=sys.stderr)
        if not checks["pairs_reorder_the_retriever"]:
            print(f"The teacher agreed with the retriever on "
                  f"{1 - stats['all']['reordering_weight_fraction']:.1%} of the pair weight. A "
                  f"student distilled from this can at best reproduce the bi-encoder, so "
                  f"`plus_rerank` would be a flat row no matter how the training went. Fix the "
                  f"teacher or the prompt before training.", file=sys.stderr)
        return 2
    print("\nall verdicts pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
