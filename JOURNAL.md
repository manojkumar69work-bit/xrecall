# X-Recall — Working Journal

A running record of where the project stands, what went wrong, and what was done about it.
Newest entries first in the log. Every number here comes from a file in `results/`; the file is
named next to it.

How to use this file: read **Status** to see where things are, **Open issues** to see what is
still unresolved, and the **Challenge log** to see why the code looks the way it does. Add a log
entry whenever something fails, surprises you, or forces a design change.

---

## Status (2026-10-13)

| Phase | Item | State |
|---|---|---|
| A | Corpus, fact table, 8 families, entity-disjoint cohorts | done |
| A | Hard-negative mining (`results/negatives.md`) | done |
| A | Bi-encoder fine-tune (`results/embed_training.md`) | done — batch 16, epoch 3, dev nDCG@10 0.632 |
| B | Teacher judgments + agreement gate (`results/teacher_agreement.md`) | done — synthesis excluded |
| B | Distilled reranker (`results/rerank_training.md`) | done — fused with retriever, depth 25 |
| B | Rerank latency sweep (`results/rerank_sweep.csv`) | done — knee at depth 25 |
| C | Graph traversal (`results/graph_sweep.csv`) | done — hops=1, both directions |
| C | Answerer + end-to-end + abstention (`results/abstention.json`) | done — threshold 0.35 |
| B/C | **Ablation on test, scored once** (`results/ablation.csv`) | **done 2026-10-13** |
| C | Decomposition (`retrieval/decompose.py`) | CUT (first on cut list) |
| D | HNSW sweep / compression funnel (`results/bench.md`) | done 2026-10-13 |
| D | Cost and crossover (`results/cost.md`) | done 2026-10-13 — 1,739 queries/day |
| D | BEIR transfer check (`results/transfer.md`) | done 2026-10-13 — nothing transfers |
| D | X-World bridge (`scripts/bridge_xworld.py`) | CUT — still a stub |
| A | Chunking sweep (`make chunking`) | CUT — never run; layout provisional |
| D | README tables filled from `results/` | done 2026-10-13 |
| D | `plan.md` refreshed | done 2026-10-13 |
| D | Part 14 definition-of-done pass | done 2026-10-13 — see below |

### Part 14 definition of done (2026-10-13)

| Item | State |
|---|---|
| Corpus deterministic, gold from fact table | PASS — `test_corpus_is_deterministic` |
| Splits entity-disjoint, all 8 families each | PASS — `test_splits_share_no_entities`, `test_all_eight_families_exist_in_every_cohort` |
| `make ...` reproduces headline | PASS with caveats — needs `make judgments` (API key; file cached) and `make tune-abstention`; README lists the real sequence |
| `results/` complete | PARTIAL — missing chunking sweep and bridge (cut) |
| Retrieval + end-to-end side by side | PASS — `results/ablation.csv`, README |
| One fact-level relevance function | PASS — `Corpus.relevant_passages` |
| No-truncation test | PASS — `test_no_chunk_exceeds_model_max_seq_length` |
| Compression funnel per stage, efConstruction | PASS — `results/bench.md` |
| Bridge controls | CUT |
| Citation P/R + unsupported-claim rate | PASS — rate stated as unjudgeable (extractive) |
| Abstention P/R with false-abstain | PASS |
| OOD forgetting delta | PASS — −0.030 on SciFact |
| Teacher-vs-gold agreement | PASS — 0.1055, failing, reported |
| `xrecall-bench` installs clean | PASS — fresh clone, no torch, same corpus hash `ce41d25bfb53`, scores 181 test questions (2026-10-13). Not on PyPI; README installs from git |
| README opens with results, closes with limitations | PASS — limitations now list every cut |
| No API keys in history, no real data | PASS — history scanned 2026-10-13, `.env` gitignored |

### Headline: test cohort, macro (`results/ablation.csv`)

| row | nDCG@10 | end-to-end |
|---|---|---|
| bm25 | 0.359 | 0.493 |
| dense_base | 0.325 | 0.502 |
| dense_ft | 0.632 | 0.727 |
| hybrid_rrf | 0.378 | 0.520 |
| hybrid_rrf_ft | 0.598 | 0.714 |
| plus_rerank | 0.634 | 0.734 |
| plus_graph | 0.659 | 0.734 |

Abstention on test (final stack, threshold 0.35): precision 0.667, recall 0.312, false-abstain
0.028. By mode: `nonexistent_entity` recall 0.75, `plausible_but_absent` recall 0.05.

### Resume line (spec Part 15 template, every number from `results/`)

> Built **X-Recall**, a retrieval benchmark and system over a synthetic production-operations
> corpus (6.6k passages, 8 question families, provenance-derived gold labels, service dependency
> graph). Mined hard negatives with an exact false-negative filter and fine-tuned a bi-encoder —
> nDCG@10 0.378 → 0.598, recall@20 0.480 → 0.869 over a BM25/dense hybrid baseline — then distilled
> a cross-encoder reranker from an LLM teacher's listwise judgments for a further +3.6 pt
> (+3.2 pt over an off-the-shelf MS MARCO reranker). Graph-constrained entity filtering lifted
> policy-question nDCG@10 0.674 → 0.874. Extractive answering at 73.4% end-to-end accuracy with
> 61.2% citation precision, every answer read from a passage it cites; abstains on out-of-corpus
> questions at 0.67 / 0.31 precision/recall with a 2.8% false-abstain rate. 149 ms p95 per query
> with the reranker on a laptop; int8 vectors 9.7 MB → 2.4 MB with no loss of the exact top-10;
> self-hosting beats hosted APIs above 1.7k queries/day. Released as `xrecall-bench`, a
> torch-free scoring package.

Changed from the template, on purpose:
- **Graph clause.** Template says "lifted multi-hop recall". Multi-hop recall@20 was 0.99 before
  and after, so the clause uses the family the graph actually moved (policy, test, `plus_rerank`
  → `plus_graph`).
- **"Unsupported claims" dropped.** The answerer is extractive, so that rate is 0 by
  construction. The verifiable claim is used instead.
- **Serving clause in MB, not GB.** The corpus is 6,604 passages; int8 is 9.7 → 2.4 MB with zero
  recall cost against the exact top-10 (`results/bench.md`). The crossover uses list prices
  (`results/cost.md`), not a benchmarked instance. The p95 is single-query, M4 laptop, MPS.
- **"Frontier teacher" → "LLM teacher".** The teacher was `glm-5.3-flash`, a flash tier.

Sources: macro rows of `results/ablation.csv` (test); MS MARCO gap from `results/rerank_sweep.csv`
(dev, depth 50); abstention from the `unanswerable` row of `plus_graph`.

---

## Open issues

1. **Abstention does not transfer for `plausible_but_absent`.** Dev recall 0.868 at threshold
   0.35; test recall 0.05 for that mode. On dev the lowest answerable score (procedure_lookup,
   0.36) sat right next to the threshold, so the pick was fragile. Test is scored once; report
   it, do not retune. See log entry 2026-10-13 (c).
2. **BM25 hurts the fine-tuned dense model under fusion.** `dense_ft` beats `hybrid_rrf_ft` on
   both splits — test 0.632 vs 0.598, dev 0.632 vs 0.604. With the base model fusion helped
   (dev 0.358 → 0.416). Once dense is fine-tuned, BM25 votes against it. A README sentence, not a
   fix (the ladder is fixed by the spec).
3. **Reranker gain is small.** +0.017 on dev, +0.036 on test, and it still costs multi-hop on dev
   (−0.077 at depth 50). It beats the MS MARCO control by +0.032, so the judgments were worth
   something.
4. **`policy_constraint` end-to-end is capped by a label convention** (0.750 test, 0.833 dev on
   every row). See log 2026-10-13 (d).
5. **Chunking was never swept.** All results sit on the provisional 256-token structure-aware
   layout. See log 2026-10-13 (d).
6. **`xrecall-bench` is not on PyPI.** Installs from git; publishing is a separate decision.
7. **Nothing transfers out of domain.** Final stack below the off-the-shelf encoder on all three
   BEIR sets; distilled reranker below MS MARCO on all three. See log 2026-10-13 (e).

---

## Challenge log

### 2026-10-13 (f) — Serving benchmark and cost: built after all

- New `scripts/bench_index.py` (was a stub) and `scripts/cost.py`; `make bench` runs both.
  Installed `hnswlib` into `.venv` — it was in the `retrieval` extra but never installed.
- **Bug caught in my own script.** First full run gave exact-search test nDCG 0.582 while the
  ablation says `dense_ft` is 0.632. Cause: averaged over questions, not macro over families like
  the ablation. Fixed; exact now reproduces 0.632. Rerun ~8 min.
- **HNSW (12 settings):** recall@10 vs exact 0.979–0.999. A 2.1% recall loss costs 0.065 nDCG@10
  (10%) — misses land on near-duplicate siblings. efConstruction 200 → 400 lifts recall at
  efSearch 32 from 0.979 to 0.994. Exact flat search (0.063 ms p95) is faster than the best HNSW
  setting at this size.
- **Funnel:** binary (0.3 MB) → int8 (2.4 MB) → fp32 (9.7 MB) keep 100% of the exact top-10;
  cross-encoder stage is 99.8% of latency (346 ms p95 at depth 50). Stages 1–3 are slower than
  flat fp32 here (numpy overhead).
- **Cost:** prices looked up, not invented — Cohere Rerank $2.00/1k searches, OpenAI
  text-embedding-3-small $0.02/1M tokens, AWS c7g.xlarge $0.145/h. Tokens counted with the real
  tokenizer (37.9 per query). Crossover **1,739 queries/day**. Caveats: hosted reranker is a
  different model; instance throughput not benchmarked.

### 2026-10-13 (e) — Transfer check: the stack does not survive outside its corpus

- New `scripts/transfer.py` + `make transfer`: the ladder zero-shot on SciFact, NFCorpus and FiQA
  (BEIR test qrels), reusing the in-domain components, depths, RRF k and fusion weight. Fetched
  NFCorpus (3,633 passages) and FiQA (57,638) with `scripts/fetch_ood.py`. ~35 min on the laptop,
  most of it encoding FiQA twice.
- **Sanity check passed:** `dense_ft − dense_base` on SciFact came out −0.0299, identical to the
  Part 5 forgetting check, so the new script measures the same thing.
- **Results (nDCG@10):** best row is off-the-shelf on every set (`dense_base` 0.713 SciFact /
  0.404 FiQA, `hybrid_rrf` 0.348 NFCorpus). Fine-tune costs −0.010 to −0.051. Final stack
  (`plus_rerank`) 0.611 / 0.328 / 0.292.
- **The distilled reranker is the worst transfer**: −0.082 / −0.020 / −0.046 against MS MARCO,
  which it beat by +0.032 in domain. Smoke run on 30 SciFact queries showed it first (0.579 vs
  0.769).
- **Problem: truncation.** In domain the index refuses any passage over 512 tokens; public
  passages run long (8.8% SciFact, 9.1% NFCorpus, 4.2% FiQA; 8–12% of rerank pairs). Decision:
  truncate and report the share, rather than re-chunk and lose comparability with published BEIR.
- Not built: the ~50 hand-written questions over real public postmortems.

### 2026-10-13 (d) — Filling the README exposed two more gaps

- **Family 6 end-to-end flat at 0.750 on every row.** Suspicious: BM25 and the final stack
  scored identically. Diagnosed on dev (not test): oracle extraction is 30/30, and every
  False-labelled question is answered correctly. The 5 misses are questions naming a team's
  *expired* freeze ("quarter close") on a team that also has an *active* one ("peak readiness").
  The label comes from the freeze that generated the question (ship = True); the extractor's rule
  says the active freeze governs (don't ship). Every row retrieves both freezes, so every row loses
  the same 5. Already flagged in `_extract_policy`'s docstring. Not changed — test is scored;
  written into the README as a label ceiling.
- **Chunking sweep never ran.** `results/corpus_hash.json` still says `chunking_is_provisional`.
  Running it after scoring test could pick a new winner and invalidate every trained row, so it is
  recorded as a gap in the README instead.
- README: every table filled from `results/`; status banner, reproduce steps and limitations
  rewritten to say what was cut.
- Pushed to `origin/master` as 14 commits (`8e3138e`..`81a10e4`).
- Clean-install check: the README said `pip install xrecall-bench`, which 404s — the package was
  never published. Install line now points at the git repo, and the example generates the corpus
  first (`Corpus("data/corpus")` alone fails on a fresh checkout).

### 2026-10-13 (c) — Abstention threshold was useless, then overfit

- **Problem.** First dev tune: best F1 0.32 with a 51% false-abstain rate on answerable
  questions. Freezing that would have zeroed half the end-to-end column.
- **Cause 1 — template words.** `evidence_score` scored every content word in the question.
  Template words ("runbook", "number", "page") appear in every runbook, so any passage about the
  right service covered most of a question asking for a procedure that service lacks.
- **Fix 1.** Score only the slots the router parses (service, procedure phrase, signature) —
  `_slots()` in `retrieval/answer.py`. Read from question text only, never the family.
  F1 0.32 → 0.44, still 33–41% false abstains.
- **Cause 2 — dates.** Questions say "23 March 2025", passages say `2025-03-23`. Temporal and
  synthesis scored ~0.13 and always abstained. Synthesis dates are range bounds that appear in no
  passage at all.
- **Fix 2.** Drop date slots from evidence. Dates are constraints the extractor applies, and an
  empty extraction already abstains on its own. Dev: F1 0.93, false-abstain 0.000, threshold 0.35.
- **Limit that remains, by design.** Questions are deliberately not phrased in the runbooks'
  wording, so "get more disk space on X" scores the same whether X has that runbook (family 1) or
  not (family 8). Lexical evidence cannot separate these. Test confirmed it: recall 0.05 for that
  mode.

### 2026-10-13 (b) — Answerer cited passages it did not read the answer from

- **Problem.** First end-to-end run crashed:
  `AssertionError: extracted 260 is not present in its cited passages [...]`.
- **Cause.** For family 2 the scalar (threshold) can come from a passage ranked below 5, but the
  answerer then overwrote citations with the top 5 (`CITATION_BUDGET`). The value's own source
  was dropped.
- **Fix.** The source passage keeps its slot, padded with the top-ranked rest up to the budget.
  The `_verify_extraction` guard is what caught it — keep it.

### 2026-10-13 (a) — Distilled reranker made retrieval worse

- **Problem.** First reranker run (2026-10-11): dev macro nDCG@10 0.483 vs 0.604 for
  `hybrid_rrf_ft` (−0.121). Multi-hop −0.47, causal −0.28, synthesis −0.34; but policy +0.15,
  temporal +0.09, procedure +0.03.
- **Cause.** The reranker *replaced* the retriever's order. The student is fairly query-blind
  (0.84 on holdout: scores barely change when the query changes), so on families where the
  retriever was already right it scrambled the order.
- **Probe.** Cached dev top-50 reranker scores once, then tested 3 depths × 4 weights offline
  (scratch script, not in repo). Pure reorder at depth 50 reproduced the banked 0.4829, so the
  probe was faithful.
- **Fix.** Weighted RRF of retriever rank and reranker rank:
  `score = 1/(k + retriever_rank) + w/(k + reranker_rank)`, w = 0.5
  (`rerank.fuse_with_retriever`, `RERANK_FUSION_WEIGHT`). Weights ≥ 1 gave back the multi-hop
  loss.
- **Sweep.** `results/rerank_sweep.csv`. Depth 25: 0.6217 at 99 ms rerank p95. Depth 50: 0.6211
  at 205 ms. Froze `RERANK_DEPTH = 25`. Depth-0 identity gate passed for both the distilled
  reranker and the MS MARCO control.
- **Result on test.** +0.036 macro over `hybrid_rrf_ft`.

### 2026-10-13 — Local environment: `python` not on PATH

- `make` targets call `python`, which this shell does not have; `source .venv/bin/activate`
  did not fix it inside the tool shell.
- Working form: `PYTHONPATH=. .venv/bin/python -m eval.run_eval ...`
  (without `PYTHONPATH=.`, `xrecall_bench` is not importable from a scratch script).
- No `timeout` command on macOS either.

### 2026-10-11 — Reranker v0 learned to ignore the query

- **Problem 1 — query-blind student.** Epoch 1 of the bare MiniLM backbone: its scores over a dev
  query's top-50 correlated **0.994** with its scores for the same passages under a random other
  query. It had learned which passages the teacher likes, not what the query asks. Teacher pairs
  all compare two passages under ONE query, so nothing penalised that.
- **Problem 2 — holdout lied.** First full epoch scored 0.77 holdout fidelity (floor 0.60) while
  dev nDCG@10 fell from 0.604 to **0.087**. Held-out questions about the same services rank the
  same passages, so a memorising student passed.
- **Fixes** (`scripts/train_reranker.py`):
  - Cross-query negatives: passages the teacher liked for *another* query, ranked below this
    query's own top. Unsatisfiable without reading the query. No gold label enters.
  - Query-blindness gate: an epoch above 0.9 cannot be promoted, whatever its dev score.
  - Holdout = a whole team of the train cohort (chosen by sha256 of team name), not random
    questions. Questions spanning held and training teams are dropped from both.
- **Result.** Blindness 0.98 → 0.84 by epoch 3, dev 0.483 — still −0.121 below the retriever.
  Led to the fusion fix (2026-10-13 a).

### 2026-09-21 — Teacher failed its own agreement gate

- Teacher (`cavoti:glm-5.3-flash`, listwise, over `dense_ft` top-20) disagreed with gold on
  **0.1055** of 30,229 comparable pairs — over the 0.10 gate (pitfall 16: never distill noise).
- All of it came from **synthesis** (0.406). Every other family ran 0.005–0.078. On synthesis the
  teacher (nDCG 0.414) was no better than the retriever it was shown (0.427): nothing to distil.
- Elsewhere the teacher was much better: 0.818 vs 0.613 pooled, 0.870 vs 0.330 on temporal.
- Decision: train without synthesis; its `plus_rerank` number is labelled a transfer number.
  Committed the failing gate as-is rather than rewriting it. `results/teacher_agreement.md`.
- 4 queries retrieved no gold at all — excluded from the rate, not counted as agreement.
- 13 malformed replies (2.35%) — recorded, not retried into the rate.
- Cost $0.0035 total. Money was never the constraint.

### 2026-09-21 — Would the teacher's pairs even change anything?

- Risk: if the teacher just re-emitted the retriever's order, the best student reproduces the
  bi-encoder and `plus_rerank` is a flat row before any training.
- Measured `pairs_reorder_the_retriever`: **35.6%** of pair weight disagrees with the retriever
  (floor 0.15). Something to distil. 78,434 pairs over 541 queries.
- Gold inversions (teacher puts non-gold above gold): 0.1–1.6% of weight on six families, 15.2%
  on synthesis. **Kept, not filtered** — filtering would silently turn "distilled" into
  "gold-supervised" while the README still called it distilled.
- Counts and weights disagree (policy: 35.0% of pairs, 26.9% of weight), so both are reported.
- Dropped and reported: 24,345 pairs below rank 10 on both sides (can't move nDCG@10), 11 pairs
  of byte-identical passages.

### 2026-09-13 — Teacher provider dead ends

- **OpenRouter:** 0 credits → free tier capped at 50 requests/day. Run would die at query 51
  with a partial file that resume treats as progress.
- **NVIDIA NIM (`moonshotai/kimi-k3`):** ranked well (9 clean orderings, 0 malformed, 3 inverted
  pairs in 459), then HTTP 429 on everything after ~10 queries — a burst limit the quota check
  does not catch, so retries backed off straight into it.
- **cavoti paid tiers:** HTTP 402 `available_balance_usd: 0.000000` on a zero-balance key; only
  flash tiers answer. 402 is fatal, so a paid-model run stops on query 1 instead of writing 554
  errors.
- **Settled:** `cavoti:glm-5.3-flash` (~2.3 s/call). Alternate `qwen3.8-flash` is ~5.7 s/call.
- **Inherited wrong belief:** X-World's table said cavoti returns no cost; it does (1e-05 per
  short call). It is the relay's accounting on a zero-balance key, not real spend.
- Typo'd `--provider` failed halfway through setup → now validated with `choices`.
- `make judgments` didn't name provider/model, so the data file had no record of what made it →
  both now spelled in the target.

### 2026-09-13 — Scorer conventions that would have flattered the table

Each one still produced a plausible number, which is why they were dangerous:

- **Family 7 scored on ids only** would give full marks for finding every action item and getting
  every open/closed status backwards. Now scored on (item, status) pairs.
- **`True == 1` in Python:** answering `1` scored correct, `"yes"` scored wrong. Type now checked.
- **Duplicate citations** moved the precision denominator. De-duplicated first.
- **Empty citations counted as perfect precision** (vacuous). Now 0.0 — otherwise a system games
  grounding by not citing.
- **Unsupported-claim rate over unjudgeable prose** would be an LLM judge in the headline. Prose
  counted separately; rate is `None` when nothing was checkable, not 0.0.
- **Parallel prediction lists** misalign silently when filtered. Predictions keyed by question id.
- **Abstention P/R without false-abstain rate** — a system abstaining on everything looks perfect.
  The rate is now inside the same returned dict.
- **Abstaining on an answerable question excluded** would let a system raise its average by
  refusing hard questions. Scores 0.0 instead.
- **Routing on `question.family`** would make family 8 trivially detectable. Router reads text only.
- **Extractor oracle check:** hand each family its gold passages and require the gold answer. A
  family below 1.0 there is an extractor bug that would show up as a retriever difference.
- Corpus renders thresholds and escalation targets two ways (field and prose); reading only one
  is a family-2 miss that looks like retrieval. Both patterns kept.

### 2026-09-06 — Laptop heat-soak during fine-tune

- Unthrottled burst (tried 2026-09-05): step time climbed 2.6 s → 4.4 → 13.6 → 23 s avg
  (~56 s instantaneous) within ~8 minutes. Not memory (free RAM moved 14% → 26% → 18%). An epoch
  extrapolated past 70 minutes.
- Throttled (`--gentle`): ~3.9 s/step held to the end, ~9 minutes per epoch. Costs 1.5x on paper,
  saves ~20x in practice.
- `--threads max` (10 = adding 6 efficiency cores) made it worse: every parallel op waits on the
  slowest core. Default 4 = the M4's performance cores. Training runs on MPS anyway.
- Silent runs look like stalls and get killed → per-step progress counter with ETA, and `-u` so
  piped output is not block-buffered.
- Added resumable journal, `--stop-after`, one-epoch-per-invocation targets, `--status`. 8 of 9
  epochs were resumed rather than retrained. A partial sweep writes only the journal — a table
  from the legs that finished first would look like batch 64 found nothing.

### 2026-09-06 — Fine-tune result and its fine print

- Winner batch 16, epoch 3: dev nDCG@10 0.632, **+0.274** over base; **+0.189** under RRF fusion
  (the honest headline for a hybrid system). `results/embed_training.md`.
- Batch size did not track quality: 16 beat 32 and 64 at every epoch. The collision-free batcher
  caps effective width (mean 15.9/16, 23.9/32, 30.4/64), so the sweep really tested 16/24/30.
- Forgetting check on SciFact: −0.030. Reported next to the gain.
- Loss minimum and nDCG maximum were the same epoch — luck, not a reason to select on loss.

### 2026-08-25 — Graph layer: prediction was wrong, and a pool bug

- **Design bug in the stub.** It filtered the flat result list, so a 2-hop service card at flat
  rank 800 could never surface — the one thing traversal is for. Now returns a restricted pool
  and re-ranks inside it with the same score vector.
- **Answer-key leak avoided.** `Question.entity_ids` holds the traversal result (the gold answer)
  for family 3. Seeds come from linking the question prose only; `hops` is config, never read off
  the question.
- **Entity-agnostic passages bug.** Policy clauses name no service and were excluded from the
  pool. 19% of family 3's gold is a policy clause, so multi-hop landed **0.034 below** baseline —
  the component's own family harmed by the component. Fixed by including no-entity passages in
  every pool (7 of 6,604 passages).
- **Sign-flip bug in the gate.** `dict(GRAPH_PAIRS)` read the pairs backwards and printed every
  delta with the wrong sign. Now keyed graph-config → baseline and the sign is asserted.
- **Prediction vs measurement.** Spec said graph moves multi-hop and temporal only. Actually:
  near_duplicate +0.050, policy +0.014, multi-hop +0.012, temporal +0.000. Not a leak (2 of 5
  unpredicted families, below majority). Prediction left in `GRAPH_MOVES` and the README.
- **Most of the gain is not traversal.** hops=0 (pure entity filter) gives the largest gain
  (near_duplicate +0.073). 2 hops worse than 1 (pool 6.2% → 8.9% of corpus dilutes the boost).
  Direction oracle gap ≈ 0.004; `dependencies` alone is −0.007.
- **Temporal immovable.** Baseline nDCG 0.003 / recall@20 0.035: the question's dates are
  incident dates in postmortems, the answer is changelog entries that never mention them.

### 2026-08-23 — Guarding the fine-tune rows

- Falling back to the base checkpoint when `checkpoints/bge-small-en-v1.5-ft` is missing would
  emit a `dense_ft` row identical to `dense_base` that reads as "fine-tuning did nothing". No
  fallback; the error names the command that makes the file.
- Trainer scores epochs through `eval/run_eval.py`, not its own nDCG, so curve and table can't
  disagree.
- Two pairs from one question in the same batch would make a relevant passage an in-batch
  negative. Collision-free batching; singleton batches dropped and counted.
- Training deps moved to their own extra so leaderboard users don't install `datasets`/`accelerate`.

### 2026-08-21 — False-negative rate looked wrong

- Spec expected 10–30% false negatives in mining. First implementation reported **1.6%** — over
  the whole candidate pool, the wrong denominator. Over the 16 training slots a miner keeps:
  **3.9%** (349 of 8,864). Same 417 passages, 3x apart.
- Per family: 8.8% mean (5.4–14.1%) on the three families that restate facts; exactly 0.0% on
  the four whose facts are stated once — arithmetic, not a measurement.
- Band check fails and is deliberately non-blocking. `results/negatives.md`.

### 2026-08-14 — Silent truncation, and a dev split bigger than planned

- Truncation check caught **57 of 6,288** passages being silently cut by the encoder. Chunker
  assumed 4 chars/token (English prose); this corpus measures 2.81 median, 1.78 min (markdown,
  identifiers, dates). Calibrated to 3: zero violations, longest 231 tokens vs 512 limit.
- Base encoder switched to `bge-small-en-v1.5` from `all-MiniLM-L6-v2`: MiniLM caps at 256
  tokens, which would have made 2/3 of the chunking grid (512, 1024) unencodable.
- Dev is ~24% of questions, not the 15% target: cohorts are whole teams inherited from X-World
  (3 of 12 teams). Reported, not resampled — resampling would break the X-World bridge.
- Baselines (dev recall@20): BM25 0.432, dense 0.453, hybrid 0.503. Not near the 0.95 ceiling,
  so the corpus is not too easy.
- Hybrid is not uniformly better: loses multi-hop to BM25 and temporal to dense. BM25 scores
  0.000 on temporal and 0.019 on synthesis (gold ranked 36–1500).

### 2026-08-13 — Gold-label definition attacked before training

- Grading by single canonical passage ID instead of fact-level relevance discards **20.6%** of
  correct retrievals on average — **50.6%** on procedure_lookup, 0% on stated-once families.
  Uneven harm = correlated noise between families that looks like a result.
- Recall@20 hid it (gap was negative: shrinking gold shrinks recall's denominator faster).
  Precision, MRR and discard rate showed it.
- `make attack` now fails if the corpus stops restating facts enough to matter.
  `results/relevance_attack.md`.

---

## Decisions to keep in mind

- Test cohort is scored **once**. It was scored on 2026-10-13. Any further change to retrieval,
  reranking or abstention means the test numbers describe an older system — say so if it happens.
- Cut order if behind: decomposition → index sweep → transfer check. Never cut the ablation or
  the fine-tune.
- No LLM judge in any headline number.
