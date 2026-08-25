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

> **Status: in development.** The corpus, the question families, the relevance attack and the
> frozen retrieval baselines are real and reproducible; everything from the fine-tune onward is a
> placeholder until `results/` is populated. Nothing here is reported from imagination.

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

### The ablation — cumulative, per family, nDCG@10

| Config | proc | near-dup | multi-hop | temporal | causal | policy | synth | unans | avg |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | — | — | — | — | — | — | — | — | — |
| Dense (off-the-shelf) | — | — | — | — | — | — | — | — | — |
| Hybrid RRF | — | — | — | — | — | — | — | — | — |
| + fine-tuned embeddings | — | — | — | — | — | — | — | — | — |
| + distilled reranker | — | — | — | — | — | — | — | — | — |
| + graph traversal | — | — | — | — | — | — | — | — | — |
| + decomposition | — | — | — | — | — | — | — | — | — |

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

### End-to-end and grounding

| Metric | Value |
|---|---|
| Answer accuracy (exact set F1 / EM by family) | — |
| Citation precision / recall | — / — |
| Unsupported-claim rate | — |
| Abstention precision / recall — plausible-but-absent | — / — |
| Abstention precision / recall — nonexistent entity | — / — |
| False-abstain rate (families 1–7) | — |

Abstention numbers are meaningless alone: a system that abstains on everything scores perfectly
on one column and catastrophically on the other. Both are always reported.

### Serving

| | Value |
|---|---|
| p95 @ target QPS | — |
| Index size, fp32 → int8 | — → — |
| ANN recall loss vs exact | — |
| Reranker latency knee | — |
| Self-hosting crossover volume | — queries/day |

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

The oracle row is the ceiling, and it decomposes the agent's remaining error into retrieval
versus reasoning. The two controls separate a genuine retrieval regression from tool-result
format drift — the student was behavior-cloned on results in one shape, and it can regress even
when retrieval got strictly better.

---

## Install

```bash
pip install xrecall-bench     # the benchmark only, dependency-light, no torch required
```

Score any retriever exposing `search(query, k)`:

```python
from xrecall_bench.corpus import Corpus
from xrecall_bench import questions, leaderboard

corpus = Corpus("data/corpus")
qs = questions.split_by_entity_cohort(questions.generate(corpus, seed=1), seed=1)["test"]
print(leaderboard.to_markdown(leaderboard.score(my_retriever, corpus, qs, k=20)))
```

Development:

```bash
git clone https://github.com/manojkumar69work-bit/xrecall && cd xrecall
make install && make test
make corpus && make baseline && make mine && make train-embed && make distill-rerank && make eval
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
overlap. Marked *provisional* in `results/corpus_hash.json` until the `make chunking` sweep runs and
freezes a winner — the number is recorded next to the corpus hash so a passage count is never
mistaken for a property of the corpus itself.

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
- **What synthetic evaluation does and does not prove** is the reason `results/transfer.csv`
  exists: the final stack run zero-shot on small public IR benchmarks, plus ~50 hand-written
  questions with hand-marked gold passages over real, public postmortems. Expect the fine-tuned
  embeddings to *lose* on the public benchmarks — that is the domain-adaptation trade-off, it is
  the expected result, and reporting it is worth more than a suspicious win.
- **The compression funnel is a demonstration of the pattern**, benchmarked at a corpus size
  where exact flat search would have been fine. The per-stage recall/latency table is real; the
  claim that it optimises a bottleneck at this scale would not be. The README states where it
  would start to matter.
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
