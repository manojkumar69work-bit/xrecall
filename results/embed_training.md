# Bi-encoder fine-tune (Part 5)

`BAAI/bge-small-en-v1.5` on mps, 2189 (query, positive) pairs over 554 questions, 4 mined negatives per anchor. Selection on **dev** by macro ndcg@10.

Pacing: throttle 0.50, cooldown 60s, gradient checkpointing `on`, 4 torch CPU threads. 8 of 9 epochs were resumed from a previous run's journal rather than retrained. `train s` excludes 1958s of deliberate idle.

## Per epoch, per batch size — the sweep and the curve

| batch | epoch | train loss | dev nDCG@10 | Δ vs base | dev recall@20 | steps | train s |
|---|---|---|---|---|---|---|---|
| — | 0 (base) | — | 0.3580 | — | 0.4533 | — | — |
| 16 | 1 | 1.3976 | **0.5349** | +0.1769 | 0.8782 | 134 | 413 |
| 16 | 2 | 0.5003 | **0.5990** | +0.2410 | 0.9330 | 135 | 432 |
| 16 | 3 **←** | 0.4330 | **0.6320** | +0.2740 | 0.9414 | 135 | 412 |
| 32 | 1 | 1.8601 | **0.4314** | +0.0734 | 0.6907 | 90 | 433 |
| 32 | 2 | 0.7659 | **0.5671** | +0.2091 | 0.8603 | 89 | 455 |
| 32 | 3 | 0.6489 | **0.6031** | +0.2451 | 0.8828 | 90 | 428 |
| 64 | 1 | 2.1044 | **0.5040** | +0.1460 | 0.7652 | 71 | 441 |
| 64 | 2 | 0.8578 | **0.6033** | +0.2453 | 0.8636 | 73 | 451 |
| 64 | 3 | 0.7750 | **0.6284** | +0.2704 | 0.9111 | 73 | 456 |

Winner: **batch 16, epoch 3** — dev ndcg@10 0.6320, **+0.2740** on `dense_base`.

At batch 16 the loss minimum and the dev ndcg@10 maximum are the same epoch (3), so on this run selecting on loss would have picked the same checkpoint. That is luck about where the run stopped, not a reason to select on loss — with more epochs the two curves separate, which is what the per-epoch column exists to catch.

## Under fusion, which is how the ablation will use it

| config | dev ndcg@10 |
|---|---|
| `dense_base` | 0.3580 |
| `dense_ft` | 0.6320 (+0.2740) |
| `hybrid_rrf` | 0.4158 |
| `hybrid_rrf_ft` | 0.6043 (+0.1885) |

The dense-only delta and the fused delta answer different questions. A gain that shrinks under fusion means BM25 was already retrieving some of what the fine-tune learned, and the honest headline for a hybrid system is the fused row.

## Per family, at the winning checkpoint

| family | `dense_base` | `dense_ft` | `hybrid_rrf` | `hybrid_rrf_ft` |
|---|---|---|---|---|
| `causal_recall` | 0.7233 | 0.6631 | 0.7683 | 0.8195 |
| `multi_hop_dependency` | 0.4659 | 0.7821 | 0.5535 | 0.8756 |
| `near_duplicate` | 0.3122 | 0.5202 | 0.5512 | 0.6571 |
| `policy_constraint` | 0.4732 | 0.9608 | 0.5754 | 0.6132 |
| `procedure_lookup` | 0.3734 | 0.7512 | 0.4256 | 0.6911 |
| `synthesis` | 0.0916 | 0.4640 | 0.0335 | 0.4189 |
| `temporal_change` | 0.0667 | 0.2828 | 0.0033 | 0.1546 |

## In-batch false negatives

58680 row placements were deferred across the whole sweep because the row's positive was in another batch member's gold set, or the reverse. Every one of those is a gradient that would have told the model a correct answer was wrong — the same mistake `make mine` removed from the negatives themselves at a rate of 3.9% of training slots, arriving here through the sampler instead of the negative list. A deferral costs an ordering, not an example: the row goes back in the queue and lands in a later batch.

389 rows across the sweep (at most 57 in any one epoch) could not be placed with a single independent companion and were dropped rather than trained in a batch of one, which would have had no in-batch negatives at all. That is the only path here that costs an example, so it is counted rather than left to the difference between two other numbers.

## Catastrophic forgetting

`scifact`, 300 queries over 5183 passages, scored with the same `metrics.ndcg_at_k` as the in-domain table:

| checkpoint | nDCG@10 |
|---|---|
| `BAAI/bge-small-en-v1.5` | 0.7127 |
| fine-tuned | 0.6828 (**-0.0299**) |

In-domain +0.2740, out-of-domain -0.0299 — an acceptable trade. A domain-adapted encoder is expected to lose general retrieval; the number belongs next to the gain, not in a drawer.

## Verdicts

- PASS — `fine_tune_beat_the_base_in_domain`
- PASS — `batches_carried_no_in_batch_false_negatives`
- PASS — `trained_on_the_corpus_it_was_mined_from`
- PASS — `forgetting_check_ran`
