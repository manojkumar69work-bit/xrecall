"""Part 2 — generate the corpus and fact table; optionally run the chunking sweep.

Writes data/corpus/, data/questions_{train,dev,test}.jsonl, and results/corpus_hash.json.

`--chunking-sweep` runs {256,512,1024} x {0,15%} plus the structure-aware variant against the
BM25 + off-the-shelf-dense baseline and writes six rows to results/chunking.csv. Run it once,
early. Pick one, freeze it, report that it was measured. Chunk size dominates retrieval results
more than model choice does, and most projects never notice because they never varied it.

Never re-run this after training starts: a chunking change invalidates every mined negative and
every trained checkpoint.

STATUS
------
The generator and the question set are built (steps 1 and 2). Two things this script will grow
later, deliberately not stubbed in with fake output:

  --chunking-sweep  needs `retrieval/index.py`, because the sweep is scored on the BM25 +
                    off-the-shelf-dense baseline and those must run through the same search path
                    as every other configuration or the sweep compares harnesses (step 4).
  --write-splits    needs `questions.split_by_entity_cohort` (step 3). Until then the questions
                    are written to one file and `corpus_hash.json` records the per-cohort counts,
                    so the routing can be checked against them when it lands.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xrecall_bench import questions
from xrecall_bench.corpus import GENERATOR_VERSION, generate

DEFAULT_CORPUS_DIR = "data/corpus"
DEFAULT_RESULTS_DIR = "results"


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate the X-Recall corpus.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--results", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--chunking-sweep", action="store_true",
                    help="not available until retrieval/index.py exists (step 4)")
    args = ap.parse_args()

    if args.chunking_sweep:
        print(
            "--chunking-sweep needs retrieval/index.py: the sweep is scored on the BM25 +\n"
            "off-the-shelf-dense baseline, and running it through a throwaway retriever would\n"
            "make the frozen chunking a property of that throwaway. Build step 4 first.",
            file=sys.stderr,
        )
        return 2

    corpus = generate(seed=args.seed, out_dir=args.out)
    qs = questions.generate(corpus, seed=args.seed)

    out = Path(args.out)
    with (out.parent / "questions.jsonl").open("w", encoding="utf-8") as fh:
        for q in qs:
            fh.write(json.dumps({
                "question_id": q.question_id, "family": q.family, "text": q.text,
                "gold_facts": q.gold_facts, "gold_answer": q.gold_answer,
                "entity_ids": q.entity_ids, "mode": q.mode, "hops": q.hops,
                "cohort_hint": q.cohort_hint, "answer_type": q.answer_type,
                # No gold_passages field, ever. It is derived from the fact table at eval time by
                # `Corpus.relevant_passages`, and freezing it here is exactly how the free-labels
                # property dies.
            }, sort_keys=True) + "\n")

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    hash_doc = {
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "frozen_now": corpus.frozen_now,
        "corpus_hash": corpus.hash(),
        "chunking": corpus.chunking,
        "chunking_hash": corpus.chunking_hash(),
        "chunking_is_provisional": True,   # until the Part 2 sweep runs and picks a winner
        "stores": corpus.store_stats(),
        "duplication": corpus.duplication_stats(qs),
        "questions": {
            "total": len(qs),
            "per_cohort_per_family": questions.family_counts(corpus, qs),
        },
    }
    (results / "corpus_hash.json").write_text(
        json.dumps(hash_doc, indent=2) + "\n", encoding="utf-8"
    )

    stats = corpus.store_stats()
    print(f"corpus      {stats['passages_total']} passages, {stats['units_total']} units, "
          f"{stats['facts_total']} facts, {stats['docs_total']} docs")
    print(f"chunking    {corpus.chunking} (PROVISIONAL — Part 2 sweep not run)")
    print(f"hash        {corpus.hash()}")
    print(f"questions   {len(qs)} across {len(questions.ALL_FAMILIES)} families")
    print(f"written     {out}/, {out.parent}/questions.jsonl, {results}/corpus_hash.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
