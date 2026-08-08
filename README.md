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

> **Status: in development.** Every number below is a placeholder until `results/` is populated.
> Nothing here is reported from imagination.

---

## Results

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

The rows where a component does **nothing** are as informative as the rows where it helps.
Graph traversal should move multi-hop and temporal and leave the rest flat; if it moves
everything, there is a leak.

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
make corpus && make baseline && make train-embed && make distill-rerank && make eval
```

---

## The corpus

~8–12k passages across seven stores: services (~60, with the dependency DAG), runbooks (~120),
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
- **The graph layer is not GraphRAG.** It is structured filtering plus traversal over a
  dependency graph that already existed, and it helps on exactly two families.
- **Abstention thresholds are tuned on dev and reported on test, once.**

## Licence

MIT.
