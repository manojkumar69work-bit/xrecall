# X-Recall — Plan: everything still to do

Status as of 2026-08-21: **weeks 1–2 and week 3's mining half are done and committed** — corpus,
fact table, eight question families, entity-disjoint cohorts, fact-level gold attack, chunker +
encoder selection, frozen retrieval baselines (`results/baselines.csv`), hard negatives with the
false-negative filter (`results/negatives.csv`). Everything below is the remaining work, in the
order the spec dictates. Cut order if behind: decomposition, then index sweep, then
transfer check. **Never cut the ablation table or the fine-tuning.**

---

## Phase A — Week 3: hard-negative mining + bi-encoder fine-tune

- [x] `scripts/mine_negatives.py`
  - For each training question: top-50 from the **baseline hybrid** retriever (NOT the model being
    trained — pitfall 7).
  - Drop everything in the gold set, then drop everything whose linked facts overlap the gold facts
    via `Corpus.relevant_passages` — the SAME function the evaluator uses (pitfall 8, twin of 2).
  - Keep 8–16 negatives per question.
  - Log the fraction dropped as false negatives → `results/negatives.csv`. Expect 10–30%.
  - Writes `data/negatives.jsonl`.
  - **Done.** 554 questions, 8,864 negatives, 2,189 pairs. False-negative rate **3.9%** over the
    training slots a miner keeps, 1.6% over the whole candidate pool — same 417 passages, and the
    first implementation reported the pool rate and looked like a corpus that needed no fact table.
    The 10–30% band holds per family, not corpus-wide: 8.8% mean (5.4–14.1%) on the three families
    that restate facts, exactly 0.0% on the four whose facts are each stated once. The band verdict
    therefore FAILs and is deliberately non-blocking — see the module docstring.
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

## Phase D — Week 6: serving, transfer check, X-World bridge, README

- [ ] `scripts/bench_index.py` (stub) — index sweep:
  - Exact (flat) vs HNSW {M=16,32} × {efConstruction=200,400} × {efSearch=32,64,128}.
  - Report recall-vs-exact, p95, build time, memory. **Never omit efConstruction** (pitfall 14).
  - Compression funnel, scaled to this corpus (250 → 100 → 50 → 10): binary → int8 → fp32 →
    cross-encoder. Per-stage recall + cumulative latency. Honest framing: demo of the pattern,
    exact search would have been fine at this scale.
- [ ] `results/cost.csv` — per-1k-queries self-hosted vs hosted API, crossover volume.
- [ ] Transfer check (`results/transfer.csv`):
  - Final stack zero-shot on 2–3 small BEIR sets (SciFact, NFCorpus, FiQA). Expecting a *loss* —
      report it honestly.
  - ~50 hand-written questions + hand-marked gold over real public postmortems.
  - README paragraph on what synthetic evaluation does and doesn't prove.
- [ ] `scripts/bridge_xworld.py` (stub) — X-World `search_runbooks` under four conditions:
      none / BM25 / X-Recall stack / oracle, plus **format-only** and **content-only** controls.
      Report all six rows; a regression after swap is tool-format drift until the controls say
      otherwise (pitfall 17).
- [ ] `make chunking` sweep run + freeze winner; un-provision the corpus layout in
      `results/corpus_hash.json`; hash-assert the corpus generator (pitfall 18).
- [ ] README: fill every `—` in the results tables from `results/`. Only measured numbers.
- [ ] Definition-of-done checklist pass over `X-Recall-Project-Spec.md` Part 14.

## Standing rules (from the spec, non-negotiable)

- One relevance function (`Corpus.relevant_passages`) used by miner, evaluator, leaderboard. Never a
  hand-written gold passage list.
- `eval/run_eval.py` is the only place metrics are computed.
- Same base checkpoint before/after fine-tuning (pitfall 15).
- All 8 families in every cohort; splits asserted by test.
- No LLM judge in any headline number (family 7's prose column stays separate and flagged).
- No API keys in git history. No real operational data.