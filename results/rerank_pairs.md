# Reranker training pairs

- judgments: `data/teacher_judgments.jsonl`, 554 records, 541 usable
- corpus `ce41d25bfb53` chunking `{"overlap": 0.0, "size": 256, "structure_aware": true}`
- malformed: 13 (2.4%), duplicate ids: 0, whole-list echoes of the retriever: 0
- retrieved depths seen: {20: 541}
- pairs dropped: {'below_the_metric': 24345, 'identical_text': 11} (`below_the_metric` = both ranks past 10, so nDCG@10 cannot move)

| scope | pairs | queries | pairs/query | weight | reorders retriever (count / weight) | inverts gold (count / weight) |
|---|---|---|---|---|---|---|
| all | 78434 | 541 | 145.0 | 29964.049 | 38.5% / 35.6% | 3.4% / 3.0% |
| train | 69590 | 480 | 145.0 | 26585.359 | 38.1% / 35.1% | 3.5% / 3.1% |
| holdout | 8844 | 61 | 145.0 | 3378.69 | 41.6% / 39.1% | 3.0% / 2.5% |
| family:causal_recall | 12905 | 89 | 145.0 | 4929.591 | 38.4% / 39.8% | 2.4% / 1.4% |
| family:multi_hop_dependency | 8845 | 61 | 145.0 | 3378.708 | 29.7% / 26.1% | 2.4% / 1.6% |
| family:near_duplicate | 12756 | 88 | 145.0 | 4873.431 | 45.3% / 43.7% | 0.8% / 0.4% |
| family:policy_constraint | 10146 | 70 | 144.9 | 3876.867 | 35.0% / 26.9% | 0.5% / 0.3% |
| family:procedure_lookup | 8987 | 62 | 145.0 | 3433.992 | 35.7% / 29.2% | 0.7% / 0.4% |
| family:synthesis | 12470 | 86 | 145.0 | 4763.425 | 34.5% / 31.3% | 15.5% / 15.2% |
| family:temporal_change | 12325 | 85 | 145.0 | 4708.036 | 46.8% / 45.7% | 0.1% / 0.1% |

Gold inversions are trained on, not filtered — see the module docstring. The reordering floor is a judgment call, not a derived threshold; at 0.0 the ceiling on `plus_rerank` is provably a flat ablation row.

- PASS  enough_training_queries
- PASS  judgments_mostly_parsed
- PASS  pairs_reorder_the_retriever
- PASS  holdout_is_populated