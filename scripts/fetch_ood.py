"""Materialize a public BEIR set into `data/ood/<name>/` for the out-of-domain checks.

Two parts of the project need public retrieval sets, and they need the same ones in the same
layout: Part 5's catastrophic-forgetting check (`scripts/train_embed.py`, before and after the
fine-tune) and Phase D's transfer check (the final stack, zero-shot). One fetcher, one layout, so
"the fine-tune lost 4 points on SciFact" and "the stack scores X on SciFact" are the same SciFact.

Layout written — BEIR's own, not something local, so any BEIR set dropped in by hand also works:

    data/ood/<name>/corpus.jsonl     {"_id", "title", "text"}
    data/ood/<name>/queries.jsonl    {"_id", "text"}          — judged queries only
    data/ood/<name>/qrels.tsv        query-id \t corpus-id \t score
    data/ood/<name>/meta.json        what was fetched, and when, and how much of it

These are downloads, not project data: `data/ood/` is gitignored. The meta file is what makes a
number reproducible — it records the split and the row counts, so a report can say which SciFact it
means without the 5,183 documents living in the repo.

Usage
-----
python -m scripts.fetch_ood scifact
python -m scripts.fetch_ood scifact nfcorpus fiqa
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The three the spec names for the transfer check. Split matters: BEIR's convention is that the
# qrels split is the evaluation set, and scoring the train qrels of a set you then claim as
# zero-shot transfer would be a different claim entirely.
SETS = {
    "scifact": {"hub": "BeIR/scifact", "qrels": "BeIR/scifact-qrels", "split": "test"},
    "nfcorpus": {"hub": "BeIR/nfcorpus", "qrels": "BeIR/nfcorpus-qrels", "split": "test"},
    "fiqa": {"hub": "BeIR/fiqa", "qrels": "BeIR/fiqa-qrels", "split": "test"},
}

OUT_ROOT = "data/ood"


def fetch(name: str, out_root: str | Path = OUT_ROOT) -> dict:
    """Download one set and write it in BEIR layout. Returns the meta record."""
    from datasets import load_dataset

    if name not in SETS:
        raise ValueError(f"unknown set {name!r}; known: {', '.join(sorted(SETS))}")
    spec = SETS[name]
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)

    corpus = load_dataset(spec["hub"], "corpus", split="corpus")
    queries = load_dataset(spec["hub"], "queries", split="queries")
    qrels = load_dataset(spec["qrels"], split=spec["split"])

    judged: dict[str, dict[str, int]] = {}
    for row in qrels:
        if int(row["score"]) > 0:
            judged.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    with (out / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for row in corpus:
            fh.write(json.dumps({"_id": str(row["_id"]), "title": row.get("title", ""),
                                 "text": row.get("text", "")}) + "\n")

    # Judged queries only. An unjudged query scores 0 by construction, and averaging those in would
    # report the fraction of the query file that happens to be in this split as a retrieval result.
    written_queries = 0
    with (out / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for row in queries:
            qid = str(row["_id"])
            if qid in judged:
                fh.write(json.dumps({"_id": qid, "text": row["text"]}) + "\n")
                written_queries += 1

    with (out / "qrels.tsv").open("w", encoding="utf-8") as fh:
        fh.write("query-id\tcorpus-id\tscore\n")
        for qid, rels in judged.items():
            for pid, score in rels.items():
                fh.write(f"{qid}\t{pid}\t{score}\n")

    meta = {
        "name": name,
        "hub": spec["hub"],
        "qrels_dataset": spec["qrels"],
        "qrels_split": spec["split"],
        "passages": corpus.num_rows,
        "queries_in_file": queries.num_rows,
        "queries_judged": written_queries,
        "judgements": sum(len(rels) for rels in judged.values()),
        "gold_per_query_mean": round(
            sum(len(rels) for rels in judged.values()) / len(judged), 2) if judged else 0.0,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Layout written")[0])
    ap.add_argument("sets", nargs="*", default=["scifact"],
                    help=f"any of: {', '.join(sorted(SETS))}")
    ap.add_argument("--out", default=OUT_ROOT)
    args = ap.parse_args()

    for name in args.sets:
        try:
            meta = fetch(name, args.out)
        except Exception as exc:                      # noqa: BLE001 — the reason is the report
            print(f"{name}: FAILED — {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(f"{name}: {meta['passages']} passages, {meta['queries_judged']} judged queries "
              f"({meta['qrels_split']} split), {meta['judgements']} judgements -> "
              f"{Path(args.out) / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
