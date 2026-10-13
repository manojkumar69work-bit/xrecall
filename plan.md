# X-Recall — Plan: everything still to do

> **Update 2026-10-13 — lean finish.** Phases A and B are done, Phase C is done except
> decomposition (cut), and the full ablation was scored once on test (`results/ablation.csv`).
> Later the same day: BEIR transfer check, index/compression sweep and cost/crossover were built.
> Cut for time: decomposition, X-World bridge, hand-written postmortem questions, chunking sweep. README is filled from `results/`. Live status and every problem hit along
> the way: `JOURNAL.md`. The original plan below is kept as written, with items ticked or marked CUT.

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
- [x] `scripts/train_embed.py` — done 2026-09-06: batch 16 epoch 3, dev nDCG@10 0.632 (+0.274)
  - Base: `BAAI/bge-small-en-v1.5` (same checkpoint as `dense_base` — the delta measures
    fine-tuning, not a model swap).
  - Loss: MultipleNegativesRankingLoss (InfoNCE), in-batch + mined negatives.
  - Largest batch that fits, gradient checkpointing; this is the candidate for a rented GPU session.
  - 1–3 epochs; **watch dev nDCG per epoch, not loss** (pitfall 10).
  - Catastrophic-forgetting check: run base + fine-tuned on a public benchmark subset, report both.
  - Deliverable: `results/embed_training.csv` — per-epoch dev nDCG, in-domain delta, OOD delta,
    false-negative rate, batch-size sensitivity.
- [x] `make mine && make train-embed`, then a per-family eval run of `dense_ft` to confirm the
      fine-tune row is real.

## Phase B — Week 4: teacher judgments + distilled reranker + ablation table (strongest cut point)

- [x] `scripts/collect_judgments.py` — done 2026-09-21; gate FAILED at 0.1055, all from synthesis, which is excluded
  - **First**: teacher-vs-gold agreement check on ~100 queries. If disagreement > ~10%, stop and
    investigate — never distill noise (pitfall 16).
  - ~2–3k training queries × top-20 from the fine-tuned bi-encoder; **listwise** ordering (report
    which you picked). Cache everything.
  - Measure per-query cost on 50 queries before the full run (~$10–20 budget).
  - Writes `data/teacher_judgments.jsonl`.
- [x] `scripts/train_reranker.py` — done 2026-10-11; fused with the retriever 2026-10-13 (w=0.5, depth 25)
  - Small 4–6 layer MiniLM-class cross-encoder, RankNet-style pairwise loss against the ordering.
  - Rerank top-50 → top-10.
  - **Latency sweep**: rerank depth {0, 10, 25, 50} × nDCG@10 × p95; report the knee.
- [x] The **money table** — scored on test 2026-10-13; decomposition row not built: cumulative ablation per family, retrieval + end-to-end side by side,
      on the frozen test cohort (`make eval`):
      BM25 → dense_base → hybrid RRF → +dense_ft → +reranker → +graph → +decomposition.
      Rows where a component does nothing are as valuable as rows where it helps.

## Phase C — Week 5: graph traversal, decomposition, abstention, grounding

- [x] `retrieval/index.py` graph-traversal config: entity resolution in the question, DAG traversal
      (k hops — dependents vs dependencies direction, with a hand-drawn 3-node test), retrieve
      restricted to passages linked to the traversed set, union with flat retrieval.
  - **Done.** `graph.traversal_augmented` returns the restricted pool; `Index` re-retrieves inside
    it with the same components over the same score vector and fuses with the flat run by the same
    RRF, so the graph row comes out of one search path. Scored as `hybrid_rrf_graph`
    (`make graph`) — a DIAGNOSTIC config, not a ladder row, because cumulative `plus_graph` sits on
    top of the reranker and still refuses to resolve. Frozen at hops=1 / both directions off the
    dev sweep (`make graph-sweep`, `results/graph_sweep.csv`): macro nDCG@10 0.416 → 0.426, macro
    recall@20 0.503 → 0.526.
  - Seeds come from linking the question PROSE, never `Question.entity_ids` — that field is the
    traversal result for family 3, i.e. the gold answer. `hops` is config for the same reason.
- [x] Ablation rows for graph: must move `multi_hop_dependency` + `temporal_change`, leave the rest
      flat. If it moves everything → leak.
  - **The prediction was wrong, and the gate says so rather than being rewritten.** `GRAPH_MOVES`
    in `eval/run_eval.py` still holds the spec's prediction; the measurement is in the README's
    graph section. What actually moved: `near_duplicate` +0.050, `policy_constraint` +0.014,
    `multi_hop_dependency` +0.012, `temporal_change` +0.000. Not a leak — 2 of 5 unpredicted
    families moved, below the majority threshold, and both are families a structured entity filter
    can legitimately help.
  - **Most of the gain is not traversal.** The hops=0 row filters on the question's entities
    without walking an edge and carries the largest gain in the sweep (`near_duplicate` +0.073).
    Two hops is worse than one. Direction is unknowable at query time and the oracle gap is ≈0.004.
  - `temporal_change` is immovable by any entity restriction: its flat baseline is nDCG@10 0.003
    and the missing predicate is a date range, not a structure. It belongs to decomposition.
  - One bug caught by this measurement and worth keeping in mind for Phase C: the pool must include
    ENTITY-AGNOSTIC passages (policy clauses name no service). Excluding them put 19% of family 3's
    gold outside a ranking that owns half the fusion, and multi-hop landed 0.034 BELOW baseline —
    the component's own family, harmed by the component. Any future restriction (a date filter for
    family 4) has the same failure mode.
- [x] `retrieval/answer.py` — extractive; wired into eval 2026-10-13, abstention threshold 0.35 from dev — end-to-end answerer with:
  - Passage citations on every answer.
  - Grounding metrics: citation precision/recall vs gold, unsupported-claim rate (strict, via fact
    table — no judge for the structured families).
  - Abstention: threshold tuned on dev once, reported on test (pitfall 13). Family 8 split into
    plausible-but-absent vs nonexistent-entity, reported separately.
  - False-abstain rate on families 1–7, always alongside abstention P/R.
- [ ] CUT — `retrieval/decompose.py` (stub) — decomposition for families 3, 4, 7. Optional: SFT X-World's
      student on collected decompositions. **First thing to cut if behind.**
- [x] Update README ablation + end-to-end tables with real numbers.

## Phase D — Week 6: serving, transfer check, X-World bridge, README

- [x] `scripts/bench_index.py` — done 2026-10-13 (`results/bench.md`) — index sweep:
  - Exact (flat) vs HNSW {M=16,32} × {efConstruction=200,400} × {efSearch=32,64,128}.
  - Report recall-vs-exact, p95, build time, memory. **Never omit efConstruction** (pitfall 14).
  - Compression funnel, scaled to this corpus (250 → 100 → 50 → 10): binary → int8 → fp32 →
    cross-encoder. Per-stage recall + cumulative latency. Honest framing: demo of the pattern,
    exact search would have been fine at this scale.
- [x] `results/cost.csv` — done 2026-10-13 (`scripts/cost.py`), crossover 1,739 queries/day — per-1k-queries self-hosted vs hosted API, crossover volume.
- [x] Transfer check — BEIR half done 2026-10-13 (`results/transfer.md`); hand-written postmortem questions CUT (`results/transfer.csv`):
  - Final stack zero-shot on 2–3 small BEIR sets (SciFact, NFCorpus, FiQA). Expecting a *loss* —
      report it honestly.
  - ~50 hand-written questions + hand-marked gold over real public postmortems.
  - README paragraph on what synthetic evaluation does and doesn't prove.
- [ ] CUT — `scripts/bridge_xworld.py` (stub) — X-World `search_runbooks` under four conditions:
      none / BM25 / X-Recall stack / oracle, plus **format-only** and **content-only** controls.
      Report all six rows; a regression after swap is tool-format drift until the controls say
      otherwise (pitfall 17).
- [ ] CUT — `make chunking` sweep (never run; layout stays provisional) run + freeze winner; un-provision the corpus layout in
      `results/corpus_hash.json`; hash-assert the corpus generator (pitfall 18).
- [x] README: fill every `—` in the results tables from `results/`. Only measured numbers.
- [x] Definition-of-done checklist (see JOURNAL.md) pass over `X-Recall-Project-Spec.md` Part 14.

## Standing rules (from the spec, non-negotiable)

- One relevance function (`Corpus.relevant_passages`) used by miner, evaluator, leaderboard. Never a
  hand-written gold passage list.
- `eval/run_eval.py` is the only place metrics are computed.
- Same base checkpoint before/after fine-tuning (pitfall 15).
- All 8 families in every cohort; splits asserted by test.
- No LLM judge in any headline number (family 7's prose column stays separate and flagged).
- No API keys in git history. No real operational data.