"""Part 6 — distil a cross-encoder from the teacher's judgments.

A 4-6 layer MiniLM-class model trained on data/teacher_judgments.jsonl, reranking the top-50
from the bi-encoder down to top-10.

Evaluate on the ENTITY-DISJOINT test cohort. Evaluating a reranker on the negatives it trained
on is silent and inflates everything (pitfall 3) — the cohort split prevents it, but only if
tests/test_splits.py actually asserts the disjointness.

Report the latency cost honestly alongside the quality gain: the depth sweep
{0, 10, 25, 50} x nDCG@10 x p95 goes in results/ablation.csv. There is usually a knee around 25.
"""

raise NotImplementedError
