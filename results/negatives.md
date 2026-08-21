# Hard-negative mining (Part 5)

`hybrid_rrf` top-50 over the **train** cohort, 554 questions, 16 negatives each.

| Family | gold | labelled drop | false neg /q | **batch rate** | pool rate | kept | thin | entity | kind | store | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `causal_recall` | 6.74 | 2.26 | 2.27 | **14.1%** | 4.8% | 16.0 | 0% | 13% | 86% | 100% | 12.9 |
| `multi_hop_dependency` | 3.02 | 2.63 | 0.0 | **0.0%** | 0.0% | 16.0 | 0% | 93% | 13% | 13% | 10.1 |
| `near_duplicate` | 3.09 | 1.0 | 1.49 | **5.4%** | 3.0% | 16.0 | 0% | 64% | 46% | 75% | 10.0 |
| `policy_constraint` | 2.0 | 1.53 | 0.0 | **0.0%** | 0.0% | 16.0 | 0% | 52% | 37% | 52% | 9.5 |
| `procedure_lookup` | 3.0 | 0.94 | 1.27 | **6.9%** | 2.6% | 16.0 | 0% | 83% | 21% | 21% | 9.8 |
| `synthesis` | 4.58 | 2.1 | 0.0 | **0.0%** | 0.0% | 16.0 | 0% | 98% | 11% | 66% | 8.7 |
| `temporal_change` | 4.21 | 0.62 | 0.0 | **0.0%** | 0.0% | 16.0 | 0% | 99% | 4% | 12% | 8.5 |

**batch rate** — of the negatives a miner without the fact table would have *trained on*
(16 per question), the share that carry a gold fact. **pool rate** —
the same count over every candidate retrieved. The batch rate is the headline because the
harm happens in the loss function, and false negatives are restatements of the answer, so
the retriever ranks them high and they land in the slots a miner keeps. Averaging over the
whole pool dilutes the harm with slots that were never at risk.

**labelled drop** = passages a label file would have caught on its own. **thin** = questions
left under 8 negatives. **entity / kind / store** = share of the kept
negatives that name a question entity / carry a gold fact's kind / come from a store the
gold set also lives in — the hardness of what training will actually see.

- Pooled batch rate **3.9%** (349 of 8864 training slots) against a pool rate of 1.6% (417 of 26834 candidates) — the same numerator, 3x apart.
- On the families that restate their facts (causal_recall, near_duplicate, procedure_lookup): **8.8%** mean, 5.4% to 14.1%.
- Exactly 0.0% on multi_hop_dependency, policy_constraint, synthesis, temporal_change: every fact behind those answers is stated in one passage, so the strict and fact-expanded gold sets are identical and no false negative can exist. Arithmetic, not a measurement — which is why the band is checked against the affected families and not the corpus.
- 8864 negatives kept, fill rate 100.0% at a 8-negative floor; 2189 (query, positive) pairs available.
- Excluded for having no gold fact to pair against: unanswerable: 87. Family 8 is abstention training data, not contrastive training data.

The three affected families are the same three the Part 3 relevance attack found its
discard rate on (`results/relevance_attack.md`), reached from the other direction and
sharing no code but the fact table.

## Verdicts

- PASS — `filter_removed_real_false_negatives`
- PASS — `questions_are_deep_enough_to_train_on`
- FAIL — `affected_families_inside_the_expected_band`
