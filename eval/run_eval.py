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
"""

raise NotImplementedError
