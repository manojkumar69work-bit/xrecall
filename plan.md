# X-Recall — Plan: everything still to do

Status as of 2026-08-17: **weeks 1–2 of the spec are done and committed** — corpus, fact table,
eight question families, entity-disjoint cohorts, fact-level gold attack, chunker + encoder
selection, frozen retrieval baselines (`results/baselines.csv`). Everything below is the remaining
work, in the order the spec dictates. Cut order if behind: decomposition, then index sweep, then
transfer check. **Never cut the ablation table or the fine-tuning.**

---

## Phase A — Week 3: hard-negative mining + bi-encoder fine-tune

- [ ] `scripts/mine_negatives.py` (currently `raise NotImplementedError`)
  - For each training question: top-50 from the **baseline hybrid** retriever (NOT the model being
    trained — pitfall 7).
  - Drop everything in the gold set, then drop everything whose linked facts overlap the gold facts
    via `Corpus.relevant_passages` — the SAME function the evaluator uses (pitfall 8, twin of 2).
  - Keep 8–16 negatives per question.
  - Log the fraction dropped as false negatives → `results/negatives.csv`. Expect 10–30%.
  - Writes `data/negatives.jsonl`.
- [ ] `scripts/train_embed.py` (stub)
  - Base: `BAAI/bge-small-en-v1.5` (same checkpoint as `dense_base` — the delta measures
    fine-tuning, not a model swap).
  - Loss: MultipleNegativesRankingLoss (InfoNCE), in-batch + mined negatives.
  - Largest batch that fits, gradient checkpointing; this is the candidate for a rented GPU session.
  - 1–3 epochs; **watch dev nDCG per epoch, not loss** (pitfall 10).
  - Catastrophic-forgetting check: run base + fine-tuned on a public benchmark subset, report both.
  - Deliverable: `results/embed_training.csv` — per-epoch dev nDCG, in-domain delta, OOD delta,
    false-negative rate, batch-size sensitivity.
- [ ] `make mine && make train-embed`, then a per-family eval run of `dense_ft` to confirm the
      fine-tune row is real.

## Phase B — Week 4: teacher judgments + distilled reranker + ablation table (strongest cut point)

- [ ] `scripts/collect_judgments.py` (stub)
  - **First**: teacher-vs-gold agreement check on ~100 queries. If disagreement > ~10%, stop and
    investigate — never distill noise (pitfall 16).
  - ~2–3k training queries × top-20 from the fine-tuned bi-encoder; **listwise** ordering (report
    which you picked). Cache everything.
  - Measure per-query cost on 50 queries before the full run (~$10–20 budget).
  - Writes `data/teacher_judgments.jsonl`.
- [ ] `scripts/train_reranker.py` (stub)
  - Small 4–6 layer MiniLM-class cross-encoder, RankNet-style pairwise loss against the ordering.
  - Rerank top-50 → top-10.
  - **Latency sweep**: rerank depth {0, 10, 25, 50} × nDCG@10 × p95; report the knee.
- [ ] The **money table**: cumulative ablation per family, retrieval + end-to-end side by side,
      on the frozen test cohort (`make eval`):
      BM25 → dense_base → hybrid RRF → +dense_ft → +reranker → +graph → +decomposition.
      Rows where a component does nothing are as valuable as rows where it helps.

## Phase C — Week 5: graph traversal, decomposition, abstention, grounding

- [ ] `retrieval/index.py` graph-traversal config: entity resolution in the question, DAG traversal
      (k hops — dependents vs dependencies direction, with a hand-drawn 3-node test), retrieve
      restricted to passages linked to the traversed set, union with flat retrieval.
- [ ] Ablation rows for graph: must move `multi_hop_dependency` + `temporal_change`, leave the rest
      flat. If it moves everything → leak.
- [ ] `retrieval/answer.py` (stub) — end-to-end answerer with:
  - Passage citations on every answer.
  - Grounding metrics: citation precision/recall vs gold, unsupported-claim rate (strict, via fact
    table — no judge for the structured families).
  - Abstention: threshold tuned on dev once, reported on test (pitfall 13). Family 8 split into
    plausible-but-absent vs nonexistent-entity, reported separately.
  - False-abstain rate on families 1–7, always alongside abstention P/R.
- [ ] `retrieval/decompose.py` (stub) — decomposition for families 3, 4, 7. Optional: SFT X-World's
      student on collected decompositions. **First thing to cut if behind.**
- [ ] Update README ablation + end-to-end tables with real numbers.