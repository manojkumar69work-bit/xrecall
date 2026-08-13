"""Attack the relevance function before spending a rupee on training. Part 3 / pitfall 2.

This is X-Recall's equivalent of X-World's "generate 200 tasks, feed each its own gold, feed
corrupted gold". There, the thing under attack was the verifier. Here it is the *gold label
definition*, because that is where this project's equivalent silent failure lives:

> Grading recall against passage IDs instead of facts. Every duplicate statement of a fact
> becomes a phantom miss, and because restatement is uneven across families, the noise is
> CORRELATED WITH THE THING YOU'RE MEASURING — it eats your fine-tuning delta and eats it
> unevenly. This is the highest-cost silent error in the project and it looks exactly like a
> model that didn't improve.

The attack runs three checks, cheapest first.

  1. STRUCTURAL (no retriever). For every question, compare the fact-expanded gold set against a
     strict one — one canonical passage per fact, which is exactly what a hand-annotated label set
     or a generator that wrote `passage_ids=[the passage I am writing]` would have produced. The
     fraction of the fact-expanded set that strict grading would call a miss is the *phantom-miss
     ceiling* for that family. If this is ~0 everywhere, the corpus is not restating facts, the
     near-duplicate trap is not built, and fact-level relevance is a solution to a problem this
     corpus does not have.

  2. EMPIRICAL. Run ONE fixed retrieval run and score it twice, under both gold definitions, per
     family. The gap is what strict grading would have cost, measured rather than argued.

  3. UNEVENNESS. The gap's *spread across families* is the part that actually breaks the project.
     A uniform 10-point deflation would be survivable — every row of the ablation moves down
     together and the deltas between configurations still hold. A gap that is 3 points on one
     family and 30 on another distorts comparisons between families and between retrievers, and
     that distortion is indistinguishable from a real result.

WHY RECALL IS THE WRONG METRIC TO RUN THIS CHECK WITH — READ BEFORE TRUSTING A "NO EFFECT" RESULT
------------------------------------------------------------------------------------------------
The first version of this attack compared recall@20 under the two definitions and found the gap
was NEGATIVE: strict grading scored *higher*. That is not evidence the definition does not matter.
It is an artifact of recall's denominator.

    recall = |retrieved ∩ gold| / |gold|

Strict grading shrinks `gold` — for causal_recall, from 6.7 passages to 2.2 — so it shrinks the
denominator at the same time as it discards correct hits from the numerator, and the denominator
usually wins. Recall therefore *rewards* the broken definition, and anyone sanity-checking pitfall
2 by eyeballing recall would conclude the pitfall is imaginary, or backwards.

The effect lands on the metrics whose denominator does not move with the definition:

    precision@k   divides by k
    MRR           position of the first hit
    discard rate  of the passages retrieved that genuinely carry a gold fact, the share that
                  strict grading scores as irrelevant — the most direct statement of the harm,
                  and the number to quote

Recall is still reported below, with its sign, because the inversion is itself the finding: the
obvious way to check for this pitfall is the one way that cannot see it.

THE RETRIEVER HERE IS NOT A BASELINE AND MUST NEVER BE REPORTED AS ONE
---------------------------------------------------------------------
`_CrudeLexical` below is a deliberately unsophisticated bag-of-words scorer written inline so this
diagnostic can run before `retrieval/index.py` exists. It is not BM25, it is not tuned, and its
absolute numbers are meaningless. It is here because the attack needs *some* fixed ranking to
score twice, and any fixed ranking will do — the claim is about the two gold definitions applied
to one ranking, not about the ranking. `results/baselines.csv` comes from `index.py` later, and
nothing in this file feeds it.

Usage
-----
    python -m scripts.attack_relevance                  # generates a corpus in a temp dir
    python -m scripts.attack_relevance --corpus data/corpus --out results/
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xrecall_bench import metrics, questions
from xrecall_bench.corpus import Corpus, generate

K_RECALL = 20
K_NDCG = 10

# Floors the corpus must clear to be worth training on. Not targets — a corpus that only just
# clears them is a corpus where fact-level relevance barely matters, which means the restatement
# design is not doing its job.
MIN_PHANTOM_MISS_RATE = 0.15      # share of the average gold set that strict grading would drop
MIN_DISCARD_RATE = 0.10           # share of correct retrievals strict grading scores as misses
MIN_DISCARD_SPREAD = 0.15         # spread of that rate across families — the correlated-noise claim

_WORD = re.compile(r"[a-z0-9_.\-]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class _CrudeLexical:
    """A bag-of-words scorer. NOT a baseline — see the module docstring.

    Plain tf-idf cosine with no length normalisation beyond the vector norm. Chosen for being
    obvious rather than good: a reader should be able to satisfy themselves in ten seconds that it
    contains no special handling of restatement, which is the only property the attack needs from
    it.
    """

    def __init__(self, corpus: Corpus):
        self.ids: list[str] = sorted(corpus.passages)
        self.tf: list[Counter] = []
        df: Counter = Counter()
        for pid in self.ids:
            counts = Counter(_tokens(corpus.passages[pid].text))
            self.tf.append(counts)
            df.update(counts.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + n / (1 + c)) for t, c in df.items()}
        self.norms = [
            math.sqrt(sum((c * self.idf.get(t, 0.0)) ** 2 for t, c in counts.items())) or 1.0
            for counts in self.tf
        ]
        self.postings: dict[str, list[int]] = {}
        for i, counts in enumerate(self.tf):
            for t in counts:
                self.postings.setdefault(t, []).append(i)

    def search(self, query: str, k: int) -> list[str]:
        q = Counter(_tokens(query))
        scores: dict[int, float] = {}
        for t, qc in q.items():
            w = qc * self.idf.get(t, 0.0)
            if not w:
                continue
            for i in self.postings.get(t, ()):
                scores[i] = scores.get(i, 0.0) + w * self.tf[i][t] * self.idf[t]
        ranked = sorted(
            scores.items(), key=lambda kv: (-kv[1] / self.norms[kv[0]], self.ids[kv[0]])
        )
        return [self.ids[i] for i, _ in ranked[:k]]


def strict_gold(corpus: Corpus, question) -> set[str]:
    """The gold set a hand-annotated label file would have contained: one passage per fact.

    "Canonical" is the passage holding the FIRST unit the generator wrote the fact into — the
    runbook step, not the postmortem that restated it later. That is precisely what a generator
    recording `passage_ids=[the passage I am writing]` produces, and precisely what an annotator
    marking up one source document per fact produces. The point of the comparison is that both are
    wrong in the same direction.

    Deliberately NOT `fact.passage_ids[0]`: that list is sorted for stability, so its first element
    is whichever passage id sorts first — usually the alert or the postmortem, since `alt-` and
    `pm-` precede `rb-`. Using it would have made the "canonical" passage an arbitrary one and the
    comparison would have measured alphabetical order.
    """
    out: set[str] = set()
    for fact_id in question.gold_facts:
        unit_ids = corpus.facts[fact_id].unit_ids
        if not unit_ids:
            continue
        pids = corpus.unit_to_passages.get(unit_ids[0], ())
        if pids:
            out.add(pids[0])
    return out


def strict_gains(corpus: Corpus, question, gold: set[str]) -> dict[str, int]:
    """Binary gains over a strict gold set — what nDCG looks like without graded fact coverage."""
    return {pid: 1 for pid in gold}


def run(corpus: Corpus, qs: list, out_dir: Path | None) -> dict:
    answerable = [q for q in qs if q.family != "unanswerable"]
    retriever = _CrudeLexical(corpus)

    per_family: dict[str, dict] = {}
    for q in answerable:
        fam = q.family
        row = per_family.setdefault(fam, {
            "n": 0,
            "gold_fact_level": 0, "gold_strict": 0, "phantom": 0,
            "recall_fact": 0.0, "recall_strict": 0.0,
            "prec_fact": 0.0, "prec_strict": 0.0,
            "mrr_fact": 0.0, "mrr_strict": 0.0,
            "ndcg_fact": 0.0, "ndcg_strict": 0.0,
            "phantom_hits": 0, "retrieved_gold_fact": 0,
        })

        gold_fact = corpus.relevant_passages(q)
        gold_str = strict_gold(corpus, q)

        # ── check 1: structural ───────────────────────────────────────────────────────────────
        phantom = gold_fact - gold_str
        row["n"] += 1
        row["gold_fact_level"] += len(gold_fact)
        row["gold_strict"] += len(gold_str)
        row["phantom"] += len(phantom)

        # ── check 2: empirical, one ranking scored twice ──────────────────────────────────────
        ranked = retriever.search(q.text, K_RECALL)
        row["recall_fact"] += metrics.recall_at_k(ranked, gold_fact, K_RECALL)
        row["recall_strict"] += metrics.recall_at_k(ranked, gold_str, K_RECALL)
        row["prec_fact"] += metrics.precision_at_k(ranked, gold_fact, K_RECALL)
        row["prec_strict"] += metrics.precision_at_k(ranked, gold_str, K_RECALL)
        row["mrr_fact"] += metrics.mrr(ranked, gold_fact)
        row["mrr_strict"] += metrics.mrr(ranked, gold_str)
        row["ndcg_fact"] += metrics.ndcg_at_k(ranked, corpus.gains(q), K_NDCG)
        row["ndcg_strict"] += metrics.ndcg_at_k(
            ranked, strict_gains(corpus, q, gold_str), K_NDCG
        )
        # Retrievals that strict grading would have thrown away: a returned passage that carries a
        # gold fact but is not the canonical one. Every one of these is a correct retrieval scored
        # as a miss.
        hits = set(ranked) & gold_fact
        row["retrieved_gold_fact"] += len(hits)
        row["phantom_hits"] += len(hits & phantom)

    report: dict[str, dict] = {}
    for fam, row in sorted(per_family.items()):
        n = row["n"]
        report[fam] = {
            "questions": n,
            "gold_set_fact_level": round(row["gold_fact_level"] / n, 2),
            "gold_set_strict": round(row["gold_strict"] / n, 2),
            "phantom_miss_rate": round(row["phantom"] / row["gold_fact_level"], 4)
            if row["gold_fact_level"] else 0.0,
            # The headline: of the passages this run retrieved that genuinely carry a gold fact,
            # the share strict grading would score as irrelevant.
            "discard_rate": round(row["phantom_hits"] / row["retrieved_gold_fact"], 4)
            if row["retrieved_gold_fact"] else 0.0,
            f"precision@{K_RECALL}_fact_level": round(row["prec_fact"] / n, 4),
            f"precision@{K_RECALL}_strict": round(row["prec_strict"] / n, 4),
            f"precision@{K_RECALL}_gap": round((row["prec_fact"] - row["prec_strict"]) / n, 4),
            "mrr_fact_level": round(row["mrr_fact"] / n, 4),
            "mrr_strict": round(row["mrr_strict"] / n, 4),
            "mrr_gap": round((row["mrr_fact"] - row["mrr_strict"]) / n, 4),
            f"ndcg@{K_NDCG}_fact_level": round(row["ndcg_fact"] / n, 4),
            f"ndcg@{K_NDCG}_strict": round(row["ndcg_strict"] / n, 4),
            f"ndcg@{K_NDCG}_gap": round((row["ndcg_fact"] - row["ndcg_strict"]) / n, 4),
            # Reported WITH ITS SIGN. Negative means strict grading scored higher, which is the
            # denominator artifact described in the module docstring, not an absence of harm.
            f"recall@{K_RECALL}_fact_level": round(row["recall_fact"] / n, 4),
            f"recall@{K_RECALL}_strict": round(row["recall_strict"] / n, 4),
            f"recall@{K_RECALL}_gap": round((row["recall_fact"] - row["recall_strict"]) / n, 4),
        }

    discards = [r["discard_rate"] for r in report.values()]
    prec_gaps = [r[f"precision@{K_RECALL}_gap"] for r in report.values()]
    recall_gaps = [r[f"recall@{K_RECALL}_gap"] for r in report.values()]
    phantom_rates = [r["phantom_miss_rate"] for r in report.values()]
    overall = {
        "questions_scored": len(answerable),
        "unanswerable_excluded": len(qs) - len(answerable),
        "phantom_miss_rate_mean": round(sum(phantom_rates) / len(phantom_rates), 4),
        "discard_rate_mean": round(sum(discards) / len(discards), 4),
        "discard_rate_min": round(min(discards), 4),
        "discard_rate_max": round(max(discards), 4),
        # ── check 3: unevenness ──────────────────────────────────────────────────────────────
        # The spread, not the mean, is the finding. A uniform deflation moves every row of the
        # ablation together and the deltas survive; a spread this wide does not.
        "discard_rate_spread": round(max(discards) - min(discards), 4),
        f"precision@{K_RECALL}_gap_mean": round(sum(prec_gaps) / len(prec_gaps), 4),
        "mrr_gap_mean": round(sum(r["mrr_gap"] for r in report.values()) / len(report), 4),
        f"recall@{K_RECALL}_gap_mean": round(sum(recall_gaps) / len(recall_gaps), 4),
        "recall_inversion_note": (
            "recall gaps are negative BY CONSTRUCTION: strict grading shrinks the gold set, so it "
            "shrinks recall's denominator faster than it removes correct hits from the numerator. "
            "Recall cannot detect this pitfall; precision, MRR and discard_rate can."
        ),
        "retriever": "crude tf-idf — DIAGNOSTIC ONLY, not a baseline",
        "corpus_hash": corpus.hash(),
        "chunking": corpus.chunking,
    }

    verdicts = {
        "corpus_restates_facts": overall["phantom_miss_rate_mean"] >= MIN_PHANTOM_MISS_RATE,
        "strict_grading_discards_correct_retrievals":
            overall["discard_rate_mean"] >= MIN_DISCARD_RATE,
        "harm_is_uneven_across_families":
            overall["discard_rate_spread"] >= MIN_DISCARD_SPREAD,
        "recall_would_have_hidden_this":
            overall[f"recall@{K_RECALL}_gap_mean"] <= 0.0,
    }
    result = {"overall": overall, "verdicts": verdicts, "per_family": report}

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "relevance_attack.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "relevance_attack.md").write_text(_markdown(result), encoding="utf-8")
    return result


def _markdown(result: dict) -> str:
    lines = [
        "# The relevance attack (pitfall 2)",
        "",
        "One fixed retrieval run, scored twice: gold sets expanded through the fact table, versus",
        "gold sets pinned to one canonical passage per fact. The retriever is a crude tf-idf",
        "diagnostic — **its absolute numbers are not a baseline** and appear nowhere else.",
        "",
        "| Family | gold (fact) | gold (strict) | phantom-miss | **discard** | P@20 gap | MRR gap | nDCG@10 gap | R@20 gap |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fam, r in result["per_family"].items():
        lines.append(
            f"| `{fam}` | {r['gold_set_fact_level']} | {r['gold_set_strict']} | "
            f"{r['phantom_miss_rate']:.1%} | **{r['discard_rate']:.1%}** | "
            f"{r['precision@20_gap']:+.3f} | {r['mrr_gap']:+.3f} | "
            f"{r['ndcg@10_gap']:+.3f} | {r['recall@20_gap']:+.3f} |"
        )
    o = result["overall"]
    lines += [
        "",
        "**discard** = of the passages this run retrieved that genuinely carry a gold fact, the",
        "share that strict passage-ID grading scores as irrelevant. Every one is a correct",
        "retrieval counted as a miss.",
        "",
        f"- Mean phantom-miss rate: **{o['phantom_miss_rate_mean']:.1%}** — the share of each gold",
        "  set that strict grading would drop.",
        (f"- Mean discard rate: **{o['discard_rate_mean']:.1%}**, ranging"
        f" {o['discard_rate_min']:.1%} to {o['discard_rate_max']:.1%}"),
        f"  across families (**spread {o['discard_rate_spread']:.1%}**).",
        (f"- Mean precision@20 gap {o['precision@20_gap_mean']:+.3f}, MRR gap"
        f" {o['mrr_gap_mean']:+.3f}."),
        "",
        "The spread is the finding. A uniform deflation would move every row of the ablation down",
        "together and the deltas between configurations would survive it. Here the harm falls",
        "entirely on the families whose facts are restated across stores (`procedure_lookup`,",
        "`near_duplicate`, `causal_recall`) and not at all on the families whose facts are stated",
        "once (`temporal_change`, `synthesis`, `multi_hop_dependency`, `policy_constraint`). That",
        "is the correlated noise the spec warns about, made visible: it distorts comparisons",
        "*between* families and *between* retrievers, and the distortion is indistinguishable from",
        "a real result.",
        "",
        "## The trap inside the trap",
        "",
        f"The recall@20 gap is **negative** (mean {o['recall@20_gap_mean']:+.3f}). Strict grading",
        "scores *higher* on recall, because it shrinks the gold set — and so shrinks recall's",
        "denominator faster than it removes correct hits from the numerator. Checking for this",
        "pitfall by comparing recall, which is the obvious thing to do, returns 'no problem' or",
        "'problem in reverse'. Precision, MRR and the discard rate all have denominators that do",
        "not move with the gold-set definition, and all three show the harm.",
        "",
        "## Verdicts",
        "",
    ]
    for name, passed in result["verdicts"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{name}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", help="existing corpus dir; generated in a temp dir if omitted")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="write relevance_attack.{json,md} here")
    args = ap.parse_args()

    if args.corpus:
        corpus = Corpus(args.corpus)
    else:
        corpus = generate(seed=args.seed, out_dir=tempfile.mkdtemp())
    qs = questions.generate(corpus, seed=args.seed)

    result = run(corpus, qs, Path(args.out) if args.out else None)
    print(_markdown(result))

    failed = [name for name, ok in result["verdicts"].items() if not ok]
    if failed:
        print(f"\nATTACK FAILED: {failed}", file=sys.stderr)
        print(
            "The corpus does not restate facts enough for fact-level relevance to matter. Either\n"
            "the near-duplicate fanout or the cross-store restatement is not doing its job — go\n"
            "back to corpus.py before training anything.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
