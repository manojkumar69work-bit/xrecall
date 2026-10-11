# Distilled reranker

- base `nreimers/MiniLM-L6-H384-uncased`, RankNet weighted by |Δdiscount@10|, 4 queries/step, lr 3e-05, 3 epoch(s), device mps
- judgments `data/teacher_judgments.jsonl`; corpus `ce41d25bfb53`; fingerprint `99a8a60e180b9dbd`
- trained on 394 queries / 57119 pairs; holdout 50 queries
- **not distilled: synthesis** — the teacher-agreement gate failed on it (module docstring). Its `plus_rerank` column is a transfer number.

Agreement gate, re-checked on the families that train:

- PASS  causal_recall: disagreement 0.0563
- PASS  multi_hop_dependency: disagreement 0.078
- PASS  near_duplicate: disagreement 0.0239
- PASS  policy_constraint: disagreement 0.0214
- PASS  procedure_lookup: disagreement 0.0196
- PASS  temporal_change: disagreement 0.0052

Holdout fidelity floor (a student that reproduces the retriever): 0.6421. Dev baseline `hybrid_rrf_ft` macro nDCG@10: 0.6043.

Query blindness (holdout scores vs the same passages under another holdout query; ~1.0 ignores the query): an epoch above 0.9 cannot be promoted.

| epoch | train loss | holdout fidelity (w / unw) | query blindness | dev nDCG@10 | Δ vs hybrid_rrf_ft | rerank p95 | train s |
|---|---|---|---|---|---|---|---|
| 1 | 0.58147 | 0.7283 / 0.6937 | 0.9783 | 0.2449 | -0.3594 | 250.63ms | 190.7 |
| 2 | 0.33745 | 0.8185 / 0.7774 | 0.8313 | 0.4785 | -0.1258 | 242.64ms | 214.0 |
| 3 **promoted** | 0.28319 | 0.8207 / 0.7808 | 0.8392 | 0.4829 | -0.1214 | 242.44ms | 216.3 |

Per family on dev, promoted epoch 3 vs `hybrid_rrf_ft`:

| family | hybrid_rrf_ft | plus_rerank | Δ |
|---|---|---|---|
| causal_recall | 0.8195 | 0.5414 | -0.2781 |
| multi_hop_dependency | 0.8756 | 0.4086 | -0.4670 |
| near_duplicate | 0.6571 | 0.6109 | -0.0462 |
| policy_constraint | 0.6132 | 0.7675 | +0.1543 |
| procedure_lookup | 0.6911 | 0.7232 | +0.0321 |
| synthesis (not trained on) | 0.4189 | 0.0797 | -0.3392 |
| temporal_change | 0.1546 | 0.2490 | +0.0944 |

Dev, not test: the frozen test cohort is scored once, by `make eval`.
