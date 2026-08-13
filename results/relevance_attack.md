# The relevance attack (pitfall 2)

One fixed retrieval run, scored twice: gold sets expanded through the fact table, versus
gold sets pinned to one canonical passage per fact. The retriever is a crude tf-idf
diagnostic — **its absolute numbers are not a baseline** and appear nowhere else.

| Family | gold (fact) | gold (strict) | phantom-miss | **discard** | P@20 gap | MRR gap | nDCG@10 gap | R@20 gap |
|---|---|---|---|---|---|---|---|---|
| `causal_recall` | 6.68 | 2.23 | 66.6% | **50.0%** | +0.112 | +0.000 | -0.219 | -0.332 |
| `multi_hop_dependency` | 2.94 | 2.94 | 0.0% | **0.0%** | +0.000 | +0.000 | -0.039 | +0.000 |
| `near_duplicate` | 3.0 | 1.0 | 66.7% | **43.7%** | +0.035 | +0.095 | -0.256 | -0.381 |
| `policy_constraint` | 2.0 | 2.0 | 0.0% | **0.0%** | +0.000 | +0.000 | +0.000 | +0.000 |
| `procedure_lookup` | 2.22 | 1.0 | 54.9% | **50.6%** | +0.023 | +0.181 | +0.095 | -0.043 |
| `synthesis` | 4.49 | 4.49 | 0.0% | **0.0%** | +0.000 | +0.000 | +0.000 | +0.000 |
| `temporal_change` | 4.14 | 4.14 | 0.0% | **0.0%** | +0.000 | +0.000 | +0.000 | +0.000 |

**discard** = of the passages this run retrieved that genuinely carry a gold fact, the
share that strict passage-ID grading scores as irrelevant. Every one is a correct
retrieval counted as a miss.

- Mean phantom-miss rate: **26.9%** — the share of each gold
  set that strict grading would drop.
- Mean discard rate: **20.6%**, ranging 0.0% to 50.6%
  across families (**spread 50.6%**).
- Mean precision@20 gap +0.024, MRR gap +0.040.

The spread is the finding. A uniform deflation would move every row of the ablation down
together and the deltas between configurations would survive it. Here the harm falls
entirely on the families whose facts are restated across stores (`procedure_lookup`,
`near_duplicate`, `causal_recall`) and not at all on the families whose facts are stated
once (`temporal_change`, `synthesis`, `multi_hop_dependency`, `policy_constraint`). That
is the correlated noise the spec warns about, made visible: it distorts comparisons
*between* families and *between* retrievers, and the distortion is indistinguishable from
a real result.

## The trap inside the trap

The recall@20 gap is **negative** (mean -0.108). Strict grading
scores *higher* on recall, because it shrinks the gold set — and so shrinks recall's
denominator faster than it removes correct hits from the numerator. Checking for this
pitfall by comparing recall, which is the obvious thing to do, returns 'no problem' or
'problem in reverse'. Precision, MRR and the discard rate all have denominators that do
not move with the gold-set definition, and all three show the harm.

## Verdicts

- PASS — `corpus_restates_facts`
- PASS — `strict_grading_discards_correct_retrievals`
- PASS — `harm_is_uneven_across_families`
- PASS — `recall_would_have_hidden_this`
