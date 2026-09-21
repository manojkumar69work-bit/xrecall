# Teacher agreement — `cavoti:glm-5.3-flash`, listwise

Top-20 from `dense_ft`, 541 queries judged of 554 called.

## The gate (pitfall 16)

- disagreement **0.1055** (threshold 0.1) over 30229 comparable (gold, non-gold) pairs
- from **537** queries that carried a pair; 4 retrieved no gold at all and are excluded rather than scored as agreement
- malformed replies 13 (0.0235) — recorded, not retried into the rate
- teacher nDCG@10 **0.8179** vs retriever **0.6134** on the same 20 passages
- returned the retriever's order verbatim on 0 queries

## Per family

| family | queries | disagreement | teacher nDCG@10 | retriever nDCG@10 |
|---|---|---|---|---|
| `causal_recall` | 89 | 0.0563 | 0.8969 | 0.6193 |
| `multi_hop_dependency` | 61 | 0.078 | 0.8688 | 0.8835 |
| `near_duplicate` | 88 | 0.0239 | 0.9073 | 0.4619 |
| `policy_constraint` | 70 | 0.0214 | 0.9204 | 0.9627 |
| `procedure_lookup` | 62 | 0.0196 | 0.9568 | 0.8285 |
| `synthesis` | 86 | 0.4058 | 0.4137 | 0.4268 |
| `temporal_change` | 81 | 0.0052 | 0.8704 | 0.3298 |

## Cost

$0.0035 total, $0.00001/query

## Verdicts

- FAIL — `teacher_agrees_with_gold`
- PASS — `enough_queries_carried_a_comparable_pair`
- PASS — `teacher_produced_the_requested_format`
- PASS — `teacher_did_not_echo_the_retriever`
