"""The ONLY place metrics are computed for a reported number.

One nDCG implementation, used by training checkpoints, the ablation table and the leaderboard
alike. The maths lives in `xrecall_bench/metrics.py` so it can ship in the package; this file is
the single caller that turns it into a row in `results/`.

If a training script grows its own quick nDCG "just to watch the curve", the curve and the table
will disagree at some point and there is no way to tell which was right. Import from here.

Usage
-----
    python -m eval.run_eval --configs bm25,dense_base,hybrid_rrf --split dev
    python -m eval.run_eval --split test --ablation

Rules this file enforces
------------------------
- Retrieval and end-to-end metrics reported SIDE BY SIDE, never one alone.
- Per family, always. The average is for the abstract.
- Gold sets expanded from the fact table at call time via Corpus.relevant_passages.
- Gold-set size per family reported alongside recall@k — a family whose gold set exceeds k is
  unwinnable at that k, and that must be visible rather than read as a model failure.
- Family 7's judged prose column is separate and flagged. No LLM judge touches the headline.
- Abstention P/R always accompanied by the false-abstain rate on families 1-7.

The cumulative ablation (--ablation), which IS the project — every row a day of work and a claim
that can be defended:

    BM25 -> dense (off-the-shelf) -> hybrid RRF -> + fine-tuned embeddings
         -> + distilled reranker -> + graph traversal -> + decomposition

The rows where a component does NOTHING are as valuable as the rows where it helps. Graph
traversal should move multi-hop and temporal and leave the other five flat; if it moves
everything, there is a leak.

Writes results/ablation.csv.

STATUS — read before quoting a number out of this file
------------------------------------------------------
Only the retrieval layer exists. There is no answerer yet (`retrieval/answer.py` is a stub), so
end-to-end, grounding and abstention have nothing to score, and the side-by-side rule above cannot
be honoured. Rather than print a retrieval-only table that looks like the finished one, this file
requires `--retrieval-only` to be passed explicitly and stamps `layers=retrieval` into every row
it writes. When the answerer lands, that flag stops being required and the missing columns fill in.

`--ablation` needs configs that do not exist yet (fine-tune, reranker, graph, decomposition) and
says so rather than emitting a short table under the name of the full one.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.index import CONFIGS, Index, config_for
from xrecall_bench import leaderboard, questions
from xrecall_bench.corpus import Corpus

BASELINE_CONFIGS = ("bm25", "dense_base", "hybrid_rrf")

# The Part 5 gate: if hybrid RRF already retrieves nearly everything, the corpus is too easy and no
# amount of fine-tuning will produce a defensible delta on it. Checked here, before any training
# spend, and reported as a verdict rather than left to the reader's judgement.
NEAR_CEILING_RECALL_20 = 0.95

CSV_COLUMNS = (
    "config", "split", "family", "n",
    "recall@1", "recall@5", "recall@20", "precision@20", "ndcg@10", "mrr",
    "gold_size_mean", "gold_size_median", "gold_size_max", "gold_exceeds_k_pct",
    "layers", "corpus_hash", "chunking_hash", "embed_model", "components",
    # The truncation audit travels with the numbers. A results file that cannot answer "was
    # anything silently truncated when this was scored" is the file that made the mistake possible.
    "max_seq_length", "max_passage_tokens",
)


def evaluate(corpus, qs, config_name: str, *, k: int = 20, embed_model: str | None = None,
             cache_dir: str | None = None) -> tuple[dict, dict]:
    """Score one named config. Returns (leaderboard results, retriever description).

    `embed_model` overrides the checkpoint the config would resolve on its own. It exists for one
    caller — the Part 5 training script, scoring each epoch's checkpoint as it is written — and it
    is the reason that script has no nDCG of its own. A training curve computed by the trainer and
    a table computed here would eventually disagree, with no way to tell which was right.

    `cache_dir` moves the vector cache. Per-epoch checkpoints are scored once and never again, and
    their embeddings would otherwise pile up next to the ones the reported rows are scored from.
    """
    config = config_for(config_name, corpus.chunking, embed_model=embed_model)
    if cache_dir is not None:
        config.cache_dir = cache_dir
    index = Index(corpus, config)
    return leaderboard.score(index, corpus, qs, k=k), index.describe()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("STATUS")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--configs", default=",".join(BASELINE_CONFIGS),
                    help=f"comma-separated, from: {', '.join(CONFIGS)}")
    ap.add_argument("--split", default="dev", choices=("train", "dev", "test"))
    ap.add_argument("--ablation", action="store_true",
                    help="the cumulative ablation (needs components that do not exist yet)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--embed-model",
                    help="override the checkpoint the dense configs resolve on their own — for "
                         "scoring one epoch of the Part 5 fine-tune")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", help="csv filename inside --results (default baselines.csv)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="required while there is no answerer — see the STATUS section")
    args = ap.parse_args()

    if args.ablation:
        print(
            "--ablation is the cumulative table and it needs every component. The Part 5\n"
            "fine-tune now exists (dense_ft, hybrid_rrf_ft); the Part 6 reranker, graph traversal\n"
            "and decomposition do not. Emitting five rows under the name `ablation.csv` would put\n"
            "a table in results/ that claims to be the project's headline result while missing\n"
            "three of its seven rows. Run\n"
            "--configs bm25,dense_base,hybrid_rrf,dense_ft,hybrid_rrf_ft for now.",
            file=sys.stderr,
        )
        return 2
    if not args.retrieval_only:
        print(
            "Pass --retrieval-only. Retrieval and end-to-end metrics are supposed to be reported\n"
            "side by side, and there is no answerer yet (retrieval/answer.py is a stub), so this\n"
            "run can only fill the retrieval half. The flag exists so a half table is never\n"
            "mistaken for the whole one.",
            file=sys.stderr,
        )
        return 2

    if args.split == "test":
        print(
            "NOTE: scoring on TEST. The test cohort is for the final ablation, once. Baselines and\n"
            "every threshold are tuned on dev (pitfall 13).",
            file=sys.stderr,
        )

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    splits = questions.split_by_entity_cohort(all_qs, seed=args.seed)
    qs = splits[args.split]
    ratios = questions.observed_ratios(splits)

    print(f"corpus     {args.corpus}  hash {corpus.hash()[:12]}  chunking {corpus.chunking}")
    print(f"split      {args.split}: {len(qs)} questions "
          f"({ratios[args.split]:.0%} of {len(all_qs)}; target "
          f"{questions.SPLIT_RATIOS[args.split]:.0%})")

    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    rows: list[dict] = []
    scored: dict[str, dict] = {}
    for name in config_names:
        results, described = evaluate(corpus, qs, name, k=args.k, embed_model=args.embed_model)
        scored[name] = results
        print()
        print(f"── {name} ── {json.dumps(described, sort_keys=True)}")
        print(leaderboard.to_markdown(results))
        rows += _csv_rows(name, args.split, results, described, corpus)

    out_path = Path(args.results) / (args.out or "baselines.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written    {out_path}")

    return _report_ceiling_verdict(scored, args.k)


def _csv_rows(config: str, split: str, results: dict, described: dict, corpus) -> list[dict]:
    shared = {
        "config": config,
        "split": split,
        # Every row records what produced it. A results file that cannot be traced to a corpus
        # hash and a chunking hash is a number without provenance (pitfall 18).
        "layers": "retrieval",
        "corpus_hash": corpus.hash(),
        "chunking_hash": corpus.chunking_hash(),
        "embed_model": described["embed_model"] or "",
        "components": "+".join(described["components"]),
        "max_seq_length": described.get("max_seq_length", ""),
        "max_passage_tokens": described.get("max_passage_tokens", ""),
    }
    rows = []
    for family, row in results["families"].items():
        rows.append({**shared, "family": family, **{c: row.get(c) for c in CSV_COLUMNS
                                                    if c in row}})
    rows.append({**shared, "family": "macro", "n": results["questions_scored"],
                 **{c: results["macro"].get(c) for c in CSV_COLUMNS if c in results["macro"]}})
    return rows


def _report_ceiling_verdict(scored: dict[str, dict], k: int) -> int:
    """Part 5's gate, stated as a verdict: is this corpus still worth training on?"""
    hybrid = scored.get("hybrid_rrf")
    if not hybrid:
        return 0
    print()
    print("── the Part 5 gate ──")
    macro = hybrid["macro"]["recall@20"]
    per_family = {f: row["recall@20"] for f, row in hybrid["families"].items()}
    saturated = sorted(f for f, v in per_family.items() if v >= NEAR_CEILING_RECALL_20)
    print(f"hybrid_rrf macro recall@20 = {macro:.3f} (near-ceiling threshold "
          f"{NEAR_CEILING_RECALL_20})")
    if saturated:
        print(f"saturated families: {', '.join(saturated)}")
    if macro >= NEAR_CEILING_RECALL_20:
        print(
            "FAIL — hybrid is already near-ceiling. The corpus is too easy: go back to Part 2 and\n"
            "make the near-duplicates harder before training anything. Finding this out now costs\n"
            "a day; finding it out after the fine-tune costs two weeks."
        )
        return 1
    print("PASS — there is headroom for the trained rows to move into.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
