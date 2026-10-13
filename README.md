# X-Recall

**A retrieval benchmark and system over a synthetic production-operations corpus — with gold
relevance labels that are free, exact, and derived from provenance rather than annotation.**

Sibling to [X-World](../xworld), which distils multi-step tool use into a small local model.
Same domain, same evaluation discipline, the other half of the job description.

> *"if we take `auth-cache` down for maintenance, which tier-1 services page, and has this
> bitten us before?"*
>
> Answering that needs the service catalog, a two-hop traversal of the dependency graph, the
> tier annotations, the paging policy, and a search across four hundred postmortems for a prior
> incident with the same signature. No single document contains the answer. Top-5 cosine
> similarity over chunked markdown does not come close.

The corpus is generated, so **which passages contain each answer is known by construction.**
Gold relevance labels — the single most expensive thing in retrieval research, and the reason
most RAG projects are evaluated by vibes — are free here, exact, and as numerous as needed.

```
question ──→ [decompose if multi-hop] ──→ ┌─ BM25 ─────────────┐
                                          ├─ dense (finetuned) ├─→ fuse ─→ rerank ─→ top-k
                                          └─ graph traversal ──┘         (cross-encoder)
                                                                              │
                                    ┌─────────────────────────────────────────┤
                                    │                                         │
                            enough evidence?                          not in corpus
                                    │                                         │
                                    └─→ answer, with passage citations        └─→ abstain
```

> **Status (2026-10-13):** the full ablation — retrieval and end-to-end — has been scored once on
> the frozen test cohort. Built: corpus, eight families, fine-tuned bi-encoder, distilled reranker,
> graph layer, extractive answerer with abstention. Transfer check on three public BEIR sets, ANN sweep, compression
> funnel and cost model: done. Cut for time: decomposition and the X-World bridge. Every number below is read from
> `results/`; nothing is reported from imagination. Working log: `JOURNAL.md`.

---

## Results

### Baselines — frozen before anything is trained

`make baseline`, dev cohort (271 questions, 233 answerable), recall@20, fact-level gold, corpus
`ce41d25b`. BM25 is `rank_bm25` at k1=1.5/b=0.75; dense is `BAAI/bge-small-en-v1.5` off the shelf;
hybrid is RRF at k=60 over both at candidate depth 200.

| Family | BM25 | Dense (off-the-shelf) | Hybrid RRF | gold set |
|---|---|---|---|---|
| `causal_recall` | **0.628** | 0.662 | 0.667 | 6.3 |
| `multi_hop_dependency` | **0.917** | 0.737 | 0.859 | 2.9 |
| `near_duplicate` | 0.595 | 0.453 | **0.720** | 3.0 |
| `policy_constraint` | 0.500 | 0.517 | **0.517** | 2.0 |
| `procedure_lookup` | 0.368 | 0.509 | **0.526** | 3.0 |
| `synthesis` | 0.019 | 0.191 | **0.199** | 4.1 |
| `temporal_change` | 0.000 | **0.104** | 0.035 | 3.8 |
| **macro** | 0.432 | 0.453 | **0.503** | 3.6 |

Read the per-family column, not the macro. Three things in it are the reason the project exists:

- **BM25 scores exactly 0.000 on `temporal_change` and 0.019 on `synthesis`.** Not low — nothing.
  Both families ask for a date-bounded set of one-line entries, and the window boundaries are
  *incident* dates that never appear in the changelog lines being asked for. The gold entries rank
  36–1500 rather than absent, so the evidence is retrievable and the ranking is what fails. These
  are the two families decomposition and metadata filtering exist for, and they now have a floor to
  be measured against.
- **Dense loses to BM25 on `near_duplicate` (0.453 vs 0.595).** Expected and load-bearing: sibling
  runbooks are near-identical wording with different correct values, which is exactly what an
  off-the-shelf embedding cannot separate. It is the headroom the Part 5 fine-tune is aimed at.
- **Hybrid is not uniformly better.** It wins the macro (+0.05 over dense) and five families, and
  it *loses* `multi_hop_dependency` to BM25 (0.859 vs 0.917) and `temporal_change` to dense
  (0.035 vs 0.104) — fusion averaging away a component that was right alone. An average-only table
  would have shown a clean win and hidden both.

**The Part 5 gate passes:** hybrid macro recall@20 is 0.503 against a 0.95 near-ceiling threshold.
The corpus is not too easy, so there is room for the trained rows to move into. `make baseline`
exits non-zero if that ever stops being true.

### Hard-negative mining — and the denominator that hides it

`make mine`, train cohort (554 answerable questions), `hybrid_rrf` top-50, 16 negatives kept per
question, corpus `ce41d25b`. Full table in `results/negatives.csv`, prose in
`results/negatives.md`.

| Family | gold | labelled drop | false neg /q | **batch rate** | pool rate |
|---|---|---|---|---|---|
| `causal_recall` | 6.7 | 2.3 | 2.27 | **14.1%** | 4.8% |
| `procedure_lookup` | 3.0 | 0.9 | 1.27 | **6.9%** | 2.6% |
| `near_duplicate` | 3.1 | 1.0 | 1.49 | **5.4%** | 3.0% |
| `multi_hop_dependency` | 3.0 | 2.6 | 0.00 | **0.0%** | 0.0% |
| `policy_constraint` | 2.0 | 1.5 | 0.00 | **0.0%** | 0.0% |
| `synthesis` | 4.6 | 2.1 | 0.00 | **0.0%** | 0.0% |
| `temporal_change` | 4.2 | 0.6 | 0.00 | **0.0%** | 0.0% |
| **pooled** | 3.6 | 1.6 | 0.63 | **3.9%** | 1.6% |

A false negative here is a passage that *answers the question* and would have been handed to the
training loop labelled irrelevant: a restatement of a gold fact in a document no annotator marked
up. The fact table catches every one of them exactly, which is the whole reason the corpus records
provenance. Three things in the table are worth more than the numbers:

- **The denominator decides whether you can see the problem at all.** Over every candidate the
  retriever returned, the rate is **1.6%** — 417 of 26,834. Over the slots a miner actually keeps
  and training actually consumes, the same 417 become **3.9%** — 349 of 8,864, because false
  negatives are *relevant* passages, so the retriever ranks them high and they land in the slots
  that get used. The candidates further down the pool were never at risk, and averaging over them
  dilutes the harm by 3x. This project's first implementation reported the pool rate, failed its
  own floor, and looked like a corpus that did not need a fact table.
- **Four of seven families are 0.0%, and that is arithmetic rather than a measurement.** Their
  answers are built from `change`, `action_item`, `dependency` and `policy_clause` facts, each
  stated in exactly one passage, so the strict and fact-expanded gold sets are identical and no
  false negative can exist. The spec's expected 10–30% is therefore a per-family property of
  restatement density, not a corpus constant: on the three families that restate, it is **8.8%**
  mean and 5.4–14.1%. Reporting a corpus-wide average would be reporting the family mix.
- **The three affected families are the same three the Part 3 relevance attack found its discard
  rate on** (`results/relevance_attack.md`) — two independent measurements, opposite directions,
  no shared code but the fact table.

Hardness of what training will see is reported next to the rate, because a mined negative that
shares nothing with the question is a random negative with extra steps: 86% of `causal_recall`'s
kept negatives carry a fact of the same *kind* as the answer and 100% come from a store the gold
set also lives in, while `temporal_change`'s negatives are 99% same-entity but only 4% same-kind —
the right service, the wrong sort of fact.

### The ablation — cumulative, per family, on the frozen test cohort

Scored once, on 2026-10-13 (`make eval`, `results/ablation.csv`): 213 questions, 181 with a gold
set. Every threshold, depth and weight below was frozen on dev first.

**Retrieval, nDCG@10**

| Config | proc | near-dup | multi-hop | temporal | causal | policy | synth | unans | avg |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.259 | 0.466 | 0.553 | 0.000 | 0.677 | 0.557 | 0.000 | n/a | **0.359** |
| Dense (off-the-shelf) | 0.291 | 0.183 | 0.476 | 0.081 | 0.672 | 0.469 | 0.103 | n/a | **0.325** |
| Hybrid RRF | 0.417 | 0.337 | 0.549 | 0.003 | 0.757 | 0.557 | 0.024 | n/a | **0.378** |
| + fine-tuned embeddings | 0.679 | 0.660 | 0.898 | 0.157 | 0.798 | 0.592 | 0.399 | n/a | **0.598** |
| + distilled reranker | 0.739 | 0.709 | 0.902 | 0.223 | 0.791 | 0.674 | 0.402 | n/a | **0.634** |
| + graph traversal | 0.724 | 0.739 | 0.869 | 0.210 | 0.800 | 0.874 | 0.395 | n/a | **0.659** |
| + decomposition | not built — first item on the cut list | | | | | | | | |

**End-to-end, same rows** (extractive answerer; per-family score as in the families table;
`unans` is abstention F1)

| Config | proc | near-dup | multi-hop | temporal | causal | policy | synth | unans | avg |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.312 | 0.424 | 0.986 | 0.000 | 0.968 | 0.750 | 0.011 | 0.200 | **0.493** |
| Dense (off-the-shelf) | 0.271 | 0.220 | 0.732 | 0.257 | 0.995 | 0.750 | 0.289 | 0.447 | **0.502** |
| Hybrid RRF | 0.354 | 0.278 | 0.928 | 0.031 | 0.974 | 0.750 | 0.323 | 0.256 | **0.520** |
| + fine-tuned embeddings | 0.604 | 0.654 | 1.000 | 0.574 | 0.992 | 0.750 | 0.426 | 0.417 | **0.714** |
| + distilled reranker | 0.667 | 0.635 | 1.000 | 0.667 | 0.987 | 0.750 | 0.435 | 0.435 | **0.734** |
| + graph traversal | 0.646 | 0.745 | 1.000 | 0.591 | 0.975 | 0.750 | 0.429 | 0.426 | **0.734** |

What the table says:

- **Fine-tuning is the result.** Hybrid nDCG@10 0.378 → 0.598, end-to-end 0.520 → 0.714. Nothing
  else in the ladder comes close.
- **BM25 votes against the fine-tuned encoder.** `dense_ft` alone scores 0.632 on test — above
  `hybrid_rrf_ft` (0.598). Same on dev (0.632 vs 0.604). Fusion helped the off-the-shelf encoder
  and hurts the fine-tuned one. The ladder keeps the spec's order; the gap is reported, not hidden.
- **The reranker earns +0.036**, and only because it is fused with the retriever rather than
  replacing it — see the reranker section.
- **The graph row's gain is `policy_constraint`** (+0.200) and `near_duplicate` (+0.030); it costs
  multi-hop 0.033 on test. Consistent with the dev finding that this layer is mostly an entity
  filter.
- **`policy_constraint` end-to-end is flat at 0.750 on every row, and that is a label ceiling,
  not a retriever result.** Given its gold passages the extractor is 20/20. The misses are
  questions naming a team's *expired* freeze on a team that also has an *active* one: the label
  comes from the freeze that generated the question (ship), the rule says the active freeze
  governs (don't). Every row retrieves both freezes, so every row loses the same 5.
- **`temporal_change` and `synthesis`** stay the weakest families. They are what decomposition was
  for, and decomposition was cut.

The rows where a component does **nothing** are as informative as the rows where it helps. The
prediction going in was that graph traversal moves multi-hop and temporal and leaves the rest flat,
and that if it moved everything there was a leak. It moved neither of those two the way predicted —
see below.

### Graph traversal, measured on dev (`make graph`, `make graph-sweep`)

Scored against the frozen `hybrid_rrf` baseline on the dev cohort, 233 questions with a non-empty
gold set. Not an ablation row: the cumulative `+ graph traversal` row above sits on top of the
reranker, so this pair is what isolates the component. Δ is nDCG@10.

| Δ nDCG@10 vs hybrid_rrf | hops=0 (filter only) | hops=1 `both` | hops=1 `dependents` | hops=2 `both` |
|---|---|---|---|---|
| `near_duplicate` | **+0.073** | +0.050 | +0.070 | +0.038 |
| `multi_hop_dependency` | −0.003 | **+0.012** | +0.016 | +0.004 |
| `policy_constraint` | +0.013 | +0.014 | +0.013 | +0.014 |
| `temporal_change` | −0.000 | +0.000 | −0.000 | +0.000 |
| pool kept, mean | 1.9% | 6.2% | 4.1% | 8.9% |

Frozen at **hops=1, both directions**: macro nDCG@10 0.416 → 0.426, macro recall@20 0.503 → 0.526.
Three things in this table are worth more than the gain:

- **Most of what this component buys is not traversal.** The `hops=0` column resolves the
  question's entities and restricts to their passages *without walking a single edge*, and it
  carries the largest gain in the sweep — `near_duplicate` +0.073, against +0.012 for the family
  traversal exists for. So the honest name for the bulk of this row is structured entity filtering,
  and the family it helps is the one whose difficulty is telling `checkout-api` from
  `checkout-cache`. Traversal adds a real but small amount on top, and only at one hop.
- **Two hops is worse than one, on a corpus built to reward two hops.** The second ring takes the
  pool from 6.2% of the corpus to 8.9% and the reached set from 2.6 services to 4.3, diluting the
  boost faster than it adds an answer. `test_every_cohort_has_genuine_two_hop_questions` proves the
  two-hop answers differ from the one-hop ones; this retriever still cannot cash that in.
- **Traversal direction is not knowable at query time, and the gap says how much that costs.**
  An oracle `dependents` is +0.016 on multi-hop against +0.012 for walking both ways, so guessing
  wrong half the time costs ≈0.004 — the headroom a direction classifier could recover. Walking
  `dependencies` alone is −0.007, worse than not traversing: pitfall 12 with both rows visible.

`temporal_change` does not move at any setting, and the restriction is not the reason — it fires on
every question in the family and correctly narrows to the named service. The family's flat baseline
is nDCG@10 0.003 at recall@20 0.035, because the question's two dates are *incident* dates that
appear in postmortems while the answer is in changelog entries that never mention them. Restricting
to the right entity cannot rank inside that pool; the missing predicate is temporal, not
structural, which puts the family on decomposition rather than on the graph.

One bug worth recording, because it was invisible in every number except the one it broke. The
first version restricted to passages linked to the traversed entities and nothing else, which
sounds identical and is not: 19% of `multi_hop_dependency`'s gold passages are the paging-policy
clause, and a policy clause names no service. The restricted run is half of the fusion, so it voted
hard for entity-mentioning noise against a passage it structurally could not see, and multi-hop
came in **0.034 below** the baseline it was supposed to beat. Entity-agnostic passages now join
every pool — they are 7 of 6,604 here, so it costs nothing in filter strength. A pool meant to
exclude passages about *other* services should never have excluded passages about *no* service.

### The distilled reranker — and why it is fused, not trusted

The first promoted reranker replaced the retriever's order on its top 50 and landed **0.121 below**
`hybrid_rrf_ft` on dev (`results/rerank_training.md`): +0.15 on policy, +0.09 on temporal, but
−0.47 on multi-hop and −0.28 on causal, where the retriever was already right. The student is
partly query-blind (0.84 score correlation across different queries on the holdout).

The stage now fuses the two orders by weighted RRF —
`1/(k + retriever_rank) + 0.5/(k + reranker_rank)` — chosen on dev from 3 depths × 4 weights.
Depth sweep (`results/rerank_sweep.csv`, dev):

| depth | distilled nDCG@10 | rerank p95 | MS MARCO control nDCG@10 | control p95 |
|---|---|---|---|---|
| 0 | 0.6043 (identity — PASS) | — | 0.6043 (identity — PASS) | — |
| 10 | 0.6081 | 46.9 ms | 0.6085 | 40.2 ms |
| **25** | **0.6217** | **99.1 ms** | 0.6010 | 117.2 ms |
| 50 | 0.6211 | 204.7 ms | 0.5892 | 270.8 ms |

The knee is depth 25: the same gain as 50 at half the latency. Distilled beats the off-the-shelf
MS MARCO cross-encoder by +0.032 at depth 50, so collecting judgments bought something — but not
much, and only with the retriever's vote kept.

### End-to-end and grounding

Final stack (`plus_graph`), test cohort, abstention threshold 0.35 tuned once on dev
(`results/abstention.json`):

| Metric | Value |
|---|---|
| Answer score, macro over families 1–7 | 0.734 (per family in the ablation table) |
| Citation precision / recall, macro | 0.612 / 0.647 |
| Unsupported-claim rate | unjudgeable — extractive answerer, 0 by construction, not reported as a number |
| Abstention precision (both modes) | 0.667 |
| Abstention recall — plausible-but-absent | 0.05 |
| Abstention recall — nonexistent entity | 0.75 |
| False-abstain rate (families 1–7) | 0.028 |
| Router accuracy vs true family | 1.000 |

**Abstention did not transfer.** On dev the same threshold gave F1 0.93 with zero false
abstentions. On test, `plausible_but_absent` recall is 0.05. The evidence score is lexical, and
questions are deliberately not phrased in the runbooks' wording, so "get more disk space on X"
scores the same whether X has that runbook or not. On dev the lowest-scoring answerable family sat
at 0.36 against a 0.35 threshold — the pick was fragile and test found it. Reported as measured.

The evidence score reads only the slots the router parses (service, procedure phrase, signature) and
ignores dates. Scoring the whole question let template words cover every runbook and cost a 51%
false-abstain rate on dev.

Abstention numbers are meaningless alone: a system that abstains on everything scores perfectly
on one column and catastrophically on the other. Both are always reported.

### Serving

| | Value |
|---|---|
| Search p95, final stack (single query, M4 laptop, MPS) | 148.7 ms (test) |
| Reranker latency knee | depth 25 — 99 ms rerank p95 on dev |
| Search p95 without reranker (`hybrid_rrf_ft`) | 26.3 ms (test) |
| Exact dense search p95 (6,604 x 384, single thread) | 0.063 ms |
| Index size, fp32 → int8 → binary | 9.7 MB → 2.4 MB → 0.3 MB, exact top-10 fully kept |
| ANN recall loss vs exact (HNSW, best → worst setting) | 0.1% → 2.1% recall@10; 0.005 → 0.065 nDCG@10 |
| Self-hosting crossover volume | 1,739 queries/day (list prices, see below) |
| p95 @ target QPS | not measured — single-stream only |

`make bench` (`scripts/bench_index.py`, `scripts/cost.py`; `results/bench.md`, `results/cost.md`).

**HNSW vs exact** — `dense_ft` vectors, 1,125 queries for recall and latency, test macro nDCG@10:

| M | efC | efS | recall@10 vs exact | nDCG@10 | p95 ms | build s |
|---|---|---|---|---|---|---|
| exact | | | 1.000 | 0.632 | 0.063 | — |
| 16 | 200 | 32 | 0.979 | 0.567 | 0.061 | 1.4 |
| 16 | 200 | 128 | 0.995 | 0.622 | 0.154 | 1.4 |
| 16 | 400 | 32 | 0.994 | 0.595 | 0.071 | 2.7 |
| 16 | 400 | 128 | 0.999 | 0.627 | 0.174 | 2.7 |
| 32 | 400 | 128 | 0.999 | 0.627 | 0.176 | 2.7 |

(all 12 HNSW settings in `results/index_sweep.csv`)

- **ANN recall is a loss, and it lands where it hurts.** 2.1% of the exact top-10 missing costs
  0.065 nDCG@10 — 10% of the score. The passages HNSW drops are the near-identical siblings the
  near-duplicate family is built from, which are exactly the ones whose order matters.
- **efConstruction sets the ceiling efSearch reaches.** At efSearch 32, raising efConstruction
  200 → 400 takes recall 0.979 → 0.994 for 1.3 s more build time and no query cost.
- **Exact search wins at this size.** The best HNSW setting is 2.8x slower than flat search over
  6,604 vectors and still loses 0.005 nDCG. HNSW is a demonstration here, not a deployment choice.

**Compression funnel** — binary → int8 → fp32 → cross-encoder, widths 250 → 100 → 50 → 10:

| stage | keep | exact top-10 kept | nDCG@10 | cumulative p95 ms | vectors |
|---|---|---|---|---|---|
| binary (Hamming) | 250 | 1.000 | 0.611 | 0.66 | 0.3 MB |
| int8 (dot) | 100 | 1.000 | 0.643 | 0.78 | 2.4 MB |
| fp32 (cosine) | 50 | 1.000 | 0.632 | 0.82 | 9.7 MB |
| cross-encoder (fused) | 10 | 0.768 | 0.699 | 346 | — |

Binary codes 32x smaller than fp32 keep every exact top-10 passage inside 250 candidates, so the
first three stages lose nothing. They are still 13x slower than flat fp32 search at this size —
numpy per-stage overhead on 6,604 vectors — which is the honest result: the funnel pattern is
right and pointless here. The cross-encoder is 99.8% of the funnel's latency.

**Cost.** Hosted equivalent: $2.00 per 1k queries, of which the embedding is $0.0008 — the bill is
the rerank call (Cohere Rerank, $2.00/1k searches). Self-hosted: one always-on AWS c7g.xlarge at
$0.145/h, $3.48/day at any volume. **Below 1,739 queries/day the API is cheaper.** Not like for
like: the hosted reranker is a different model (and a better one out of domain — see the transfer
check), and the instance's throughput was not benchmarked; single-stream at the laptop's p95 would
serve ~580k/day. List prices looked up 2026-10-13; sources in `results/cost.md`.

### Transfer check — zero-shot on public BEIR sets

`make transfer` (`scripts/transfer.py`, `results/transfer.md`): the same components, depths,
RRF k and fusion weight as the in-domain ladder, run zero-shot on three BEIR test sets. No graph
row — public corpora have no service graph, so the final stack here is `plus_rerank`. nDCG@10:

| Config | SciFact (5.2k, 300 q) | NFCorpus (3.6k, 323 q) | FiQA (57.6k, 648 q) |
|---|---|---|---|
| BM25 | 0.614 | 0.295 | 0.210 |
| Dense (off-the-shelf) | **0.713** | 0.344 | **0.404** |
| Dense (fine-tuned) | 0.683 | 0.334 | 0.353 |
| Hybrid RRF | 0.686 | **0.348** | 0.328 |
| Hybrid RRF (fine-tuned) | 0.681 | 0.343 | 0.312 |
| + distilled reranker (final stack) | 0.611 | 0.328 | 0.292 |
| *+ MS MARCO reranker (control)* | 0.693 | 0.347 | 0.339 |

**Nothing built for this corpus transfers.** On every set the best row is an off-the-shelf one,
and the final stack is the second-worst row after BM25:

- **The fine-tune costs 0.010–0.051** out of domain (SciFact −0.030, NFCorpus −0.010, FiQA
  −0.051) — the domain-adaptation trade the spec predicted. In domain it bought +0.274.
- **The distilled reranker is the worst transfer.** It loses to the free MS MARCO cross-encoder by
  0.020–0.082 on all three sets, while beating it by +0.032 in domain. ~400 training queries over
  one synthetic world taught it this world's passages, not relevance in general — the same
  query-blindness the training gate measured, showing up as a transfer number.
- **BM25 hurts fusion on two of three sets** (SciFact, FiQA), as it did in domain once dense was
  fine-tuned.

Public passages are not re-chunked, so the encoders truncate at 512 tokens: 8.8% of SciFact
passages, 9.1% of NFCorpus, 4.2% of FiQA, and 8–12% of rerank pairs. Re-chunking would make the
numbers incomparable with published BEIR results. The hand-written postmortem questions the spec
also asks for were not built.

### The X-World bridge

X-World's `search_runbooks` backed by four retrieval conditions, scored on X-World's frozen eval:

| Retrieval backing `search_runbooks` | Task success | Unsafe writes |
|---|---|---|
| None (policies in the system prompt) | — | — |
| BM25 | — | — |
| X-Recall final stack | — | — |
| Oracle (gold passages injected) | — | — |
| *format-only control* | — | — |
| *content-only control* | — | — |

**Not run.** `scripts/bridge_xworld.py` is still a stub. The table is kept because the design —
four conditions plus two controls — is the right one for whoever runs it.

The oracle row is the ceiling, and it decomposes the agent's remaining error into retrieval
versus reasoning. The two controls separate a genuine retrieval regression from tool-result
format drift — the student was behavior-cloned on results in one shape, and it can regress even
when retrieval got strictly better.

---

## Install

```bash
# the benchmark only, dependency-light, no torch required (not on PyPI yet)
pip install "git+https://github.com/manojkumar69work-bit/xrecall"
```

Score any retriever exposing `search(query, k)`:

```python
from xrecall_bench.corpus import Corpus, generate
from xrecall_bench import questions, leaderboard

generate(1, "data/corpus")          # seeded, ~1s; corpus hash ce41d25bfb53
corpus = Corpus("data/corpus")
qs = questions.split_by_entity_cohort(questions.generate(corpus, seed=1), seed=1)["test"]
print(leaderboard.to_markdown(leaderboard.score(my_retriever, corpus, qs, k=20)))
```

Development:

```bash
git clone https://github.com/manojkumar69work-bit/xrecall && cd xrecall
make install && make test
make corpus && make baseline && make mine && make train-embed
make judgments          # needs a teacher API key; data/teacher_judgments.jsonl is cached
make distill-rerank && make rerank-sweep
make tune-abstention    # dev only; writes results/abstention.json, which make eval requires
make eval               # the test cohort — once
```

---

## The corpus

Seven stores: services (~60, with the dependency DAG), runbooks (~120),
postmortems (~400), changelog (~3k entries), alerts (~200), noisy chat threads (~600), and
X-World's four policy documents.

Two design decisions do most of the work:

- **Near-duplicates.** Each procedural runbook exists for 3–5 services with near-identical
  wording and *different* correct values. This is what makes off-the-shelf embeddings visibly
  fail, what makes hard-negative mining produce real negatives, and what makes the fine-tuning
  delta worth reporting.
- **Noisy threads.** Runbooks are well-written and keyword-rich, so BM25 handles them. Chat
  transcripts are the opposite — misspellings, abbreviations, the answer stated once in passing.
  That asymmetry is what makes the hybrid ablation produce different rows rather than three
  copies of the same number.

**Relevance is fact-level, not passage-level.** The corpus deliberately restates facts across
stores. A passage is relevant if it contains any fact in the question's gold fact set, expanded
through the fact table at eval time by one function — `Corpus.relevant_passages` — which the
negative miner and the evaluator both import. Strict passage-ID grading would count the right
information in a different document as a miss, and because restatement is uneven across
families, that noise is correlated with the very thing being measured.

Graded relevance falls out for free: fact coverage is the nDCG gain term.

## Chunking and the encoder — measured, not defaulted

Current layout: **6,604 passages** from 11,764 units, structure-aware, 256-token budget, no
overlap. Marked *provisional* in `results/corpus_hash.json`, and it stays that way: **the
`make chunking` sweep was never run.** Every result in this README is on this one layout, which was
chosen, not measured. Running the sweep now and picking a different winner would invalidate every
trained row, so it is recorded as a gap rather than run after the test cohort was scored.

Two decisions here were forced by measurement rather than chosen, and both are worth more than the
numbers they produced:

- **Chars-per-token was wrong by 30%.** The chunker groups units under a character budget, because
  the released benchmark must chunk identically whether or not `transformers` is installed — a
  layout that depended on the real tokenizer would make passage ids depend on the install. The
  budget used the standard four-characters-per-token approximation; measured against the encoder's
  own tokenizer over all 11,764 units, this corpus runs **2.81 chars/token median, 1.78 minimum**,
  because it is markdown full of identifiers, backticked expressions and dates. The estimate is now
  calibrated to 3, and `Index._assert_no_truncation` — the pitfall-4 check — is what caught it: on
  its first real run, **57 of 6,288 passages were being silently truncated** by the encoder. That
  check is a test in the suite, not a one-off.
- **`BAAI/bge-small-en-v1.5`, not `all-MiniLM-L6-v2`.** MiniLM caps at 256 tokens, so two thirds of
  the {256, 512, 1024} chunking grid could never have been encoded, and "chunk size dominates
  retrieval more than model choice" would have been a claim about a grid the encoder never allowed.
  bge-small is the same size class (384 dims, 33M params) with a 512-token limit. It is the same
  checkpoint the Part 5 fine-tune starts from, so `dense_base → dense_ft` measures fine-tuning and
  not a model swap. bge wants an instruction prefix on queries and bare passages; that lives in one
  place and a test pins it.

## The eight question families

| # | Family | Answer type | What it kills |
|---|---|---|---|
| 1 | `procedure_lookup` | passage set | nothing — this is the baseline |
| 2 | `near_duplicate` | passage set | naive dense retrieval |
| 3 | `multi_hop_dependency` | service-id set | flat retrieval |
| 4 | `temporal_change` | change-id set | pure vector search |
| 5 | `causal_recall` | incident-id set | keyword-only |
| 6 | `policy_constraint` | boolean + citations | single-document retrieval |
| 7 | `synthesis` | item set + status | shallow k |
| 8 | `unanswerable` | abstain | everything that always answers |

Six of eight are programmatically checkable because their answers are entity sets, IDs or dates.
Only family 7's prose summary needs a judge, and it is reported in a separate flagged column —
no LLM judge touches the headline number.

Splits are **entity-disjoint cohorts**, not different seeds, and a test asserts it. Fine-tuned
embeddings memorise entity names ferociously.

## What is measured, and why each number is there

Retrieval (recall@{1,5,20}, nDCG@10, MRR) and end-to-end are reported **side by side**, per
family, everywhere. Gold-set size per family is reported alongside recall@k, because a family
whose gold set exceeds k is unwinnable at that k. The false-negative rate from hard-negative
mining is reported, because everyone who has mined negatives without labels knows it is a real
problem and has no idea what their rate was. The teacher's agreement with gold labels is
reported, because distilling a reranker from judgments that disagree with ground truth 25% of
the time is a waste of money that looks like progress.

## Limitations

- **This is a synthetic corpus.** It reproduces the shape of operational documentation — the
  near-duplication, the restatement across stores, the noise of incident channels — not any
  real fleet. No real operational data from any private source appears in it.
- **What synthetic evaluation does and does not prove.** It proves the components work on the
  failure modes the corpus was built to contain. It does not prove they generalise, and the
  transfer check says they do not: zero-shot on SciFact, NFCorpus and FiQA the final stack loses
  to the off-the-shelf encoder on every set, and the distilled reranker loses to a free MS MARCO
  checkpoint on every set. The ~50 hand-written questions over real public postmortems were not
  built.
- **Serving numbers are single-query, on one laptop.** No load test, no QPS target, and the cost
  model's instance was priced but never benchmarked. At 6,604 passages exact search beats both
  HNSW and the compression funnel; those sections demonstrate the trade-offs, they do not
  optimise a bottleneck.
- **Decomposition was not built.** `temporal_change` (0.210) and `synthesis` (0.395) are the
  families it was meant to fix, and they are the weakest in the table.
- **Abstention is lexical and it shows.** Recall 0.05 on the `plausible_but_absent` mode on test.
- **One family-6 label convention caps that family's end-to-end score** — see the ablation notes.
- **The graph layer is not GraphRAG**, and on the dev measurement it is mostly not even
  traversal. It is structured filtering over a dependency graph that already existed, plus a small
  traversal gain at one hop; it helps `near_duplicate`, `policy_constraint` and
  `multi_hop_dependency`, and does nothing at all for `temporal_change`. The prediction was
  multi-hop and temporal. See the graph section above for what was actually measured.
- **The chunking sweep's 1024-token row is unreachable** for any encoder in this size class, and
  the table will report it as unavailable rather than omitting it. Testing it would mean adopting a
  long-context embedding model unrepresentative of what a small production retriever looks like.
- **Abstention thresholds are tuned on dev and reported on test, once.**

## Licence

MIT.
