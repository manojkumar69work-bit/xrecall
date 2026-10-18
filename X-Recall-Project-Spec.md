# X-Recall — Training the Retrieval Stack for an Operational Corpus

Second flagship AI project. Written 2026-08-08.
Sibling to **X-World** (`Distillation-Project-Spec.md`) — same universe, same discipline, different half
of the job description. Hardware: MacBook M4, 16 GB unified memory + rented GPU sessions.
Teacher: a frontier hosted model via API. Corpus: a synthetic **production-operations** document
corpus you generate yourself, plus a real public corpus for the transfer check.

---

## PART 0 — Read this before you decide to build it

### Is this "better" than X-World?

No, and you should not build it believing that. X-World's RLVR + learned-escalation combination is the
rarer thing; almost nobody at your level has run SFT *and* GRPO and can explain the delta. X-Recall
will not out-rare it.

What X-Recall does is different and, for getting interviews, arguably worth more per hour: it covers
**the half of applied AI that most teams actually staff for.** Scan the JDs you'll apply to and the
requirement lists split roughly three ways — post-training, retrieval, and production LLM systems.
X-World owns the first. Your live products own the third. Nothing you have touches the second, and
retrieval is the one most companies are hiring to build *right now*.

The claim to optimize is not "my second project is better than my first." It is:

> One candidate has built the retrieval stack **and** trained the models **and** shipped the systems,
> in one domain, with measured numbers for all three.

Two flagships that rhyme are worth more than two that don't. That is why this project reuses X-World's
domain, X-World's teacher-collection code, X-World's evaluation discipline, and X-World's honesty
about what synthetic data does and doesn't prove.

### What it adds that X-World does not

| New skill | Where it lands |
|---|---|
| Contrastive / embedding training (InfoNCE, in-batch + mined hard negatives) | Part 5 |
| Cross-encoder reranking, and distilling one from a teacher's judgments | Part 6 |
| IR evaluation done properly — recall@k, nDCG@10, MRR, per-slice | Parts 3, 8 |
| ANN indexing and vector compression — HNSW params, Matryoshka, int8/binary + rescoring | Part 9 |
| Hybrid fusion (BM25 + dense + graph), and measuring what each component buys | Part 7 |
| Knowledge-graph construction and traversal-augmented retrieval | Part 4 |
| Grounding / attribution as a measured property, not a vibe | Part 3 |
| Abstention — knowing when the corpus does not contain the answer | Part 3, family 8 |
| Real data engineering — chunking, dedup, ingestion, provenance | Part 2 |

Skills-section additions once it's real (only what you actually did): sentence-transformers,
FAISS/hnswlib, pgvector, BM25/rank_bm25, contrastive learning, cross-encoder rerankers, information
retrieval evaluation, embedding quantization.

### The one idea that makes it work

X-World's leverage was that **the environment is the judge** — you generate the world, so you know the
ground truth, so verification is free and exact and needs no LLM judge.

X-Recall's leverage is the same idea moved one domain over: **you generate the corpus, so you know
which passages contain each answer.** Gold relevance labels — the single most expensive thing in
retrieval research, the reason most student RAG projects are evaluated by vibes — are free here, and
exact, and there are as many as you want.

If you take one thing from X-World into this project, take that. Everything else is mechanical.

---

## PART 0.5 — Terminology that will win you interview points

**1. Bi-encoder vs cross-encoder.** A bi-encoder embeds query and passage *independently*, so passage
vectors precompute and search is an ANN lookup — fast, and the only thing that scales to a corpus. A
cross-encoder reads query and passage *together* in one forward pass — far more accurate, and
impossible to precompute, so it can only rerank a shortlist. The standard architecture is not a
choice between them; it's retrieve-with-bi-encoder-then-rerank-with-cross-encoder, and knowing *why*
the split exists is the answer that separates you from someone who pip-installed a pipeline.

**2. Hard negatives are the entire game in embedding training.** A model trained against random
negatives learns "is this even the same topic," which BM25 already did for free. The gains come from
negatives that are topically identical and factually wrong — the `restart-payments-worker` runbook
when the question is about `restart-billing-worker`. You mine those from your own retriever's
mistakes. **And you must mine them with a model that is not the one being trained**, or you teach the
model its own blind spots.

**3. False negatives will poison your contrastive training.** Mined "negatives" that are actually
relevant but unlabelled are the standard failure of hard-negative mining. In a scraped corpus you
handle this with heuristics and hope. In yours, **provenance tells you exactly which passages are
relevant**, so you can filter false negatives exactly. Say that in an interview — it is a real
research problem that your setup happens to dissolve.

The same problem has an **evaluation-side twin that is easier to miss and more damaging**: a gold set
listing one passage per fact scores every other passage stating that fact as a miss. Training-side
false negatives corrupt the model; eval-side false negatives corrupt every number you report about
it. Part 3 handles this by defining relevance over facts rather than passages — and the two must use
the same function, or you are optimizing one target and grading another.

**4. Your reranker distillation is sequence-level KD again, but to a scalar.** You are training a
small cross-encoder on a frontier model's relevance judgments — not its logits. Same constraint as
X-World, same name, and it makes the two projects one coherent line of work. If you use the teacher's
*ordering* rather than per-pair labels, that's **listwise distillation** and it's usually stronger;
report which you did.

**5. Retrieval metrics are not accuracy.** recall@k is "did the gold passage make the shortlist" —
it upper-bounds everything downstream, so measure it separately or you will spend a week tuning a
reranker that never saw the right document. nDCG@10 is rank-sensitive and graded. MRR is the reciprocal
rank of the first hit. Report all three per family; averages hide exactly the slices that are
interesting.

**6. RAG ≠ retrieval.** The end-to-end answer can be right because the generator knew it anyway, and
wrong despite perfect retrieval. Measuring only end-to-end tells you nothing about which half to fix.
Every table in this project reports the retrieval metric and the end-to-end metric side by side.

---

## PART 0.7 — What makes this one different (read before you cut anything)

Every second student has a RAG project. The recipe — chunk documents, embed with an off-the-shelf
model, stuff top-5 into a prompt, call it a chatbot — is a weekend, and reviewers discount it on
sight. Five things here are not that, and they are the reason this is six weeks. **If you cut scope,
cut elsewhere.**

1. **You train the retrieval stack; you don't assemble it.** A fine-tuned bi-encoder on mined hard
   negatives and a distilled cross-encoder reranker. This is the difference between "I used
   embeddings" and "I trained embeddings," and it is the whole point of doing this after X-World —
   the training skills transfer directly and cost you almost nothing to reuse.
2. **Exact relevance labels, at scale, for free.** Generated corpus → known provenance → gold passage
   sets. No LLM judge in the core metric, same as X-World. Nearly every competing project is graded
   by an LLM grading itself.
3. **Question families that break specific retrievers on purpose.** Near-duplicate disambiguation
   kills naive dense retrieval. Multi-hop dependency kills flat retrieval entirely. Temporal-change
   kills pure vector search. Unanswerable kills everything that can't abstain. The per-family table
   is the plot; the average is the boring number underneath it.
4. **Abstention as a measured behaviour.** Report abstention precision and recall on the unanswerable
   family, plus false-abstain rate on the answerable ones. This is the direct analogue of X-World's
   escalation precision/recall — a system that knows what its corpus doesn't contain is a different
   claim from one that always answers.
5. **The two projects connect, and you measure the connection.** X-World's `search_runbooks` tool gets
   backed by this stack. Then measure agent task success under oracle retrieval / BM25 / your final
   stack / no retrieval. "Retrieval quality is worth __ points of agent task success" is a sentence
   almost nobody can say with a number attached, and you get it for a day's work because you built
   both halves.

Plus the artifact multiplier, same as before: **ship it as `xrecall-bench`** — corpus generator,
question families, gold labels, and a leaderboard across retrieval configurations. You're building it
anyway.

---

## PART 1 — What you are building, in plain terms

An engineer asks: *"if we take `auth-cache` down for maintenance, which tier-1 services page, and has
this bitten us before?"*

Answering that needs: the service catalog, a two-hop traversal of the dependency graph, the tier
annotations, the paging policy, and a search across four hundred postmortems for a prior incident with
the same signature. No single document contains the answer. Top-5 cosine similarity over chunked
markdown does not come close.

The end state is not a chatbot. It is a **measured retrieval system**:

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

**The deliverable is a set of measured numbers**, not a repo:

> nDCG@10 __ (BM25 __, off-the-shelf dense __), recall@20 __ → __ after fine-tuning, reranker adds
> __pt. Multi-hop recall@20 __ → __ with graph traversal. End-to-end answer accuracy __%.
> Citation precision __%, unsupported-claim rate __%. Abstention precision/recall __/__.
> p95 __ms at __ QPS; index __GB → __GB at int8 with __pt recall loss.

Same rule as X-World: build the system and never produce those numbers and the project is worth very
little. Build a mediocre system and produce them honestly and it works.

---

## PART 2 — Build the corpus first. It is the asset.

Same principle as X-World Part 1, and for the same reason: you are manufacturing the evaluation data,
and if the manufacturing is wrong every number downstream is meaningless.

### Structure

Generate deterministically from a seed. Target **8–12k passages** — large enough that retrieval is a
real problem, small enough to re-index in minutes on an M4.

| Store | Volume | What it's for |
|---|---|---|
| `services.json` | ~60 services: tier, owner, on-call rotation, dependency edges (DAG) | The graph. Tiers drive the paging policy. |
| `runbooks/` | ~120 procedural markdown docs | Single-hop lookups — **and the near-duplicate trap** |
| `postmortems/` | ~400 incident write-ups: timeline, root cause, contributing factors, action items, services, date | Causal recall, synthesis, temporal |
| `changelog.jsonl` | ~3k deploys / config changes / schema migrations, timestamped, some linked to incidents | Temporal reasoning; vector search cannot do dates |
| `alerts.jsonl` | ~200 alert definitions + firing history | Ties symptoms to services |
| `threads/` | ~600 chat-style incident channel transcripts, deliberately noisy | Where BM25 loses and dense wins — the answer is stated once, in passing, in different words |
| `policies/` | Reuse X-World's four: change management, alerting, paging, capacity | Free — already written |

**The near-duplicate trap is the most important design decision in the corpus.** Generate each
procedural runbook for 3–5 different services with near-identical wording and *different* correct
values — thresholds, queue names, escalation targets. This single choice is what makes off-the-shelf
embeddings visibly fail, what makes hard-negative mining produce real negatives, and what makes your
fine-tuning delta large enough to be worth reporting. Without it, BM25 scores 0.9 nDCG and you have no
project.

**The threads store is the second most important.** Runbooks are well-written and keyword-rich, so
BM25 handles them. Chat transcripts are the opposite — misspellings, abbreviations, the answer
buried in a reply. That asymmetry is what makes the hybrid ablation produce different rows instead of
three copies of the same number.

### Provenance is the whole trick

Every generated fact carries a record: `(fact_id, passage_ids, entity_ids, valid_from, valid_to)`.
Questions are generated **from facts**, so the gold passage set is known by construction, not
annotated. Write this in from the first line of the generator; retrofitting provenance is a rewrite.

```python
@dataclass
class Fact:
    fact_id: str
    kind: str               # threshold | owner | dependency | root_cause | action_item | ...
    subject: str            # entity id
    value: Any
    passage_ids: list[str]  # every passage that states or implies it  ← gold labels
    valid_from: date | None # temporal questions need this
```

### Chunking is a decision, not a default

Chunk size dominates retrieval results more than model choice does, and most projects never notice
because they never varied it. **Run the sweep once, early, on the BM25 + off-the-shelf-dense baseline:
{256, 512, 1024} tokens × {0, 15%} overlap, plus one structure-aware variant that splits runbooks on
headings rather than token counts.** Six rows in `results/chunking.csv`, pick one, freeze it, and
report that you measured it. Never re-tune it after training starts — a chunking change invalidates
every mined negative and every trained checkpoint.

**The structural splitting rule.** A token-count chunker slices a ten-step runbook through the middle
of step 4, and the resulting chunk holds the tail of step 3, steps 4–8, and the head of step 9. It is
semantically incoherent, it retrieves for nothing, and it makes step-level questions unanswerable.
In the structure-aware variant, **never split a markdown list item, a numbered step, or a code
block.** If a single step exceeds the target size, overflow the chunk rather than cut the unit. A
chunk that ends mid-command at `sudo systemctl restart` is a liability; a chunk carrying the full
command and its expected output is an asset. Expect the structure-aware variant to win the sweep —
and report the size distribution it produces, because variable-length chunks change what your batch
sizes and sequence budgets mean downstream.

### Ship it as a package

`xrecall-bench`: corpus generator, the eight question families, gold labels, the metric
implementations, and a leaderboard runner that scores any retriever exposing `search(query, k)`.
Dependency-light — the released artifact must not require torch to import.

---

## PART 3 — The question families and the metrics

Eight families. Six are programmatically checkable because their answers are **entity sets, IDs, or
dates** — not prose. That is deliberate: it keeps the LLM judge out of your headline number, exactly
as X-World's verifier does.

| # | Family | Example | Answer type | Kills |
|---|---|---|---|---|
| 1 | `procedure_lookup` | "how do we drain a node in the payments cluster?" | passage set | nothing — this is the baseline |
| 2 | `near_duplicate` | same procedure exists for 4 services; one is correct | passage set | naive dense retrieval |
| 3 | `multi_hop_dependency` | "take `auth-cache` down — which tier-1 services page?" | **service-id set** | flat retrieval |
| 4 | `temporal_change` | "what changed on checkout between the Feb 3 and Feb 10 incidents?" | **change-id set** | pure vector search |
| 5 | `causal_recall` | "have we seen this stack trace before?" | incident-id set | keyword-only |
| 6 | `policy_constraint` | "can we deploy billing during the quarter-end freeze?" | **boolean + citations** | single-document retrieval |
| 7 | `synthesis` | "every action item from Q1 `db-primary` incidents, and which are still open" | item set + status | shallow k |
| 8 | `unanswerable` | a fact the corpus genuinely does not contain | **abstain** | everything that always answers |

Family 8 is the rhyme with X-World's refuse case, and it is the one every RAG demo fails. Generate it
two ways — plausible-but-absent facts, and facts about entities that don't exist — and report them
separately, because the second is easy and the first is not.

### Relevance is fact-level, not passage-level

**This is the single most important rule in the evaluation, and getting it wrong silently deflates
every number in the ablation table.**

Your corpus deliberately restates the same fact across stores — a queue threshold appears in the
runbook, in the postmortem that discovered it, and in a thread where someone mentions it in passing.
If the generator assigned `fact_42` a gold set of `{passage_A}` and the retriever returns
`passage_B`, which also contains `fact_42`, strict passage-ID scoring calls that a miss. It is not a
miss. It is the right information in a different document.

> **Score relevance through the fact table.** A passage is relevant to a question if it contains any
> fact in that question's gold fact set. Build the gold passage set as
> `{p for f in question.gold_facts for p in fact_table[f].passage_ids}` at eval time — never freeze a
> hand-picked passage list.

Two consequences worth stating in the README:

- **Graded relevance comes free.** A passage covering three of the question's four gold facts is more
  relevant than one covering one. Use fact coverage as the nDCG gain term instead of binary
  relevance — you have the labels, and graded nDCG is what a search engineer expects to see.
- **Report gold-set size per family.** Multi-hop and synthesis questions will have far larger gold
  sets than a procedure lookup, and recall@20 means something different at each. A family whose gold
  set exceeds k is unwinnable at that k; check for it before you report the table.

The mirror-image error is worth naming too: **a fact restated in twelve passages makes recall@20
trivially easy.** Log the passage-count distribution per fact, and if a family's facts are heavily
duplicated, either report it or thin the restatement. It is the same corpus-too-easy check as Part 5,
one level down.

### The metrics, in three layers

**Retrieval** — recall@{1,5,20}, nDCG@10, MRR. Per family, always. The average is for the abstract;
the per-family table is the result.

**End-to-end** — exact set F1 for families 3/4/5/7, exact match for 6, passage-set recall for 1/2,
abstain-or-not for 8. Only family 7's prose summary needs a judge; report it in a separate column,
flagged, and never fold it into the headline.

**Grounding** — every answer cites passage IDs. Citation precision/recall against the gold set, and
**unsupported-claim rate**: claims in the answer not entailed by any cited passage. Because you have
provenance, you can compute the strict version — does the claimed fact appear in the fact table for
those passages — for the structured families without a judge.

**Abstention** — precision and recall on family 8, plus **false-abstain rate** on families 1–7. A
system that abstains on everything scores perfectly on one and catastrophically on the other; report
both or the number means nothing.

### Splits — entity-disjoint, not seed-disjoint

Straight from X-World, and for the same reason: a different generation seed is not a different corpus
if the same service names appear. Partition entities into train / dev / test **cohorts**, and assert
it in a test. A fine-tuned embedding model memorizes entity names ferociously — this is the single
easiest way to report a fake 20-point gain.

```python
def test_splits_share_no_entities():
    tr, dv, te = (entities_in(s) for s in (TRAIN_Q, DEV_Q, TEST_Q))
    assert tr & te == set() and tr & dv == set() and dv & te == set()
    assert all(f in families_present(te) for f in ALL_FAMILIES)  # cohort split can strand a family
```

---

## PART 4 — The graph layer

The dependency DAG already exists in `services.json`. Two things to build on it:

**Entity linking.** Every passage gets the set of entity IDs it mentions, resolved against the
catalog — including aliases and the abbreviations your thread generator introduces. This is a
dictionary match plus an alias table, not an NER model; do not over-engineer it. Report linking
precision/recall on a hand-checked sample of 100 passages so the number exists.

**Traversal-augmented retrieval.** For families 3 and 4: resolve entities in the question, traverse
the graph (k hops, direction matters — dependents vs dependencies is the classic bug), then retrieve
restricted to passages linked to the traversed set, union'd with the flat retrieval result.

The honest framing: this is **not** a "GraphRAG" reimplementation and you should not call it one.
It is structured filtering plus traversal over a graph you already have, and it helps on exactly two
families. Show the per-family ablation where it helps and the four families where it does nothing —
that table is worth more than a bigger average, because it proves you measured rather than assumed.

---

## PART 5 — Training the bi-encoder

### Baselines first, and freeze them

Before you train anything: BM25, an off-the-shelf embedding model, and hybrid RRF fusion of the two.
`results/baselines.csv`, per family. **If hybrid is already near-ceiling, your corpus is too easy —
go back to Part 2 and make the near-duplicates harder.** Finding that out now costs a day; finding it
out after training costs two weeks.

### Hard-negative mining

For each training question, take the top-50 from the **baseline hybrid** retriever (not from the model
you're about to train), drop everything in the gold set, drop everything whose linked facts overlap
the gold facts — this is the exact false-negative filter your provenance buys you — and keep 8–16 as
negatives.

**Use the same fact-level expansion as Part 3.** The training filter and the evaluation gold set must
come from one function over the fact table. If mining excludes passages by fact overlap while eval
scores by passage ID, you are training against one definition of relevance and grading against
another, and the fine-tuning delta you report is measuring the disagreement between them.

Log the fraction dropped as false negatives. It is usually 10–30% and it is the number that makes an
interviewer sit up, because everyone who has done this without labels knows it's a real problem and
has no idea what their rate was.

### The run

Base model: a small sentence-transformers-family bi-encoder in the 33M–150M range. Verify current
availability, licence and max sequence length yourself — the landscape moves monthly.

- **Loss**: MultipleNegativesRankingLoss (InfoNCE) with in-batch negatives *plus* the mined ones.
- **Batch size is a hyperparameter with teeth here** — in-batch negatives mean a larger batch is a
  harder task, and quality tracks batch size more than it tracks epochs. Use gradient checkpointing
  and the largest batch that fits; this is one of the few places 16 GB genuinely limits you, so it's
  a candidate for the rented GPU session.
- **1–3 epochs, and watch dev nDCG per epoch, not loss.** Contrastive loss falls smoothly while
  retrieval quality peaks and then degrades. Same lesson as X-World's "validation loss diverged from
  task success," different loss function.
- **Check for catastrophic forgetting.** Run the fine-tuned model on a public benchmark subset before
  and after. If in-domain gains cost you 15 points on general retrieval, say so — it's an honest,
  interesting finding about domain-adapted embeddings, and hiding it is how you get caught.

**Deliverable**: `results/embed_training.csv` — per-epoch dev nDCG, in-domain delta, out-of-domain
delta, false-negative rate in mining, batch-size sensitivity.

---

## PART 6 — Distilling the reranker

This is the part that rhymes hardest with X-World, and it reuses `collect_teacher.py` almost verbatim.

**Collect judgments.** For ~2–3k training queries, take the top-20 from the fine-tuned bi-encoder and
have the teacher rank or grade them. Two options — pick one, report which:

- **Pointwise**: teacher assigns 0–3 relevance per pair. Simple, more API calls, noisier.
- **Listwise**: teacher returns an ordering of the 20. Fewer calls, stronger signal, and the more
  defensible choice. Train against the ordering with a RankNet-style pairwise loss.

**Sanity-check the teacher against your gold labels before spending money.** You already know the
right answer for these queries — so measure the teacher's agreement with ground truth on 100 queries
first. If the teacher disagrees with your gold labels more than ~10% of the time, one of the two is
wrong, and finding out which is a better use of a day than distilling noise. This check is free and
almost nobody does it.

**Train** a small cross-encoder (a 4–6 layer MiniLM-class model) on those judgments. Rerank the top-50
from the bi-encoder down to top-10.

**Report the latency cost honestly.** A cross-encoder over 50 candidates is 50 forward passes per
query and it will dominate your p95. The sweep — rerank depth {0, 10, 25, 50} × nDCG@10 × p95 — is
the table that shows you understand a system, not just a model. There is usually a knee around 25.

---

## PART 7 — Fusion, decomposition, and the ablation that is the project

**Fusion**: Reciprocal Rank Fusion over {BM25, dense, graph}, scoring each candidate as
`Σ 1/(k + rank_i)`. RRF consumes only ranks, never scores — which is exactly why it survives in
production: BM25 returns an unbounded term-frequency score and a bi-encoder returns a cosine in
[-1, 1], and there is no principled normalization between them. Weighted-sum fusion requires you to
invent one, and it silently re-tunes itself every time either retriever changes. Do not use it as
your fusion baseline; if you want the comparison, run it once as an ablation row and show it losing.

**RRF is not parameter-free, and saying so is the point.** The constant `k` (conventionally 60)
controls how sharply top ranks dominate: small `k` weights the first few positions heavily and
favours precision; large `k` flattens toward a union of the candidate lists and favours recall. Tune
it on dev once, freeze it, and report the value. An interviewer who has shipped search will ask what
your `k` was — "60, because that's the default" is an acceptable answer only if you know what it
traded away.

**Query decomposition**: families 3, 4 and 7 need the question broken into sub-queries before anything
can retrieve. Prompt the teacher to decompose, collect a few hundred decompositions, and — if X-World's
student is trained and sitting there — SFT it on them. That's optional and it's the first thing to cut,
but if you do it, you've reused your own trained model as a component in a second system, which is a
sentence with real weight in an interview.

**The money table.** Cumulative, per family, retrieval and end-to-end side by side:

| Config | proc | near-dup | multi-hop | temporal | causal | policy | synth | unans | avg |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | | | | | | | | | |
| Dense (off-the-shelf) | | | | | | | | | |
| Hybrid RRF | | | | | | | | | |
| + fine-tuned embeddings | | | | | | | | | |
| + distilled reranker | | | | | | | | | |
| + graph traversal | | | | | | | | | |
| + decomposition | | | | | | | | | |

Every row is a day of work and a claim you can defend. The rows where a component **does nothing**
are as valuable as the rows where it helps — graph traversal should move multi-hop and temporal and
leave the rest flat, and if it moves everything, you have a leak.

---

## PART 8 — The transfer check (do not skip this)

Your corpus is synthetic. The first competent interviewer will say so. The answer is not an argument,
it's a table.

1. **Public IR benchmark.** Run the final stack zero-shot on 2–3 small BEIR datasets (SciFact,
   NFCorpus, FiQA are small and free). Expect the fine-tuned embeddings to *lose* to the base model
   here — that's the domain-adaptation trade-off, it's the expected result, and reporting it is worth
   more than a suspicious win.
2. **Real operational documents.** Assemble a few hundred real, public postmortems and incident
   write-ups — public status-page archives and the well-known open postmortem collections. No
   labels, so evaluate on a hand-written set of ~50 questions with hand-marked gold passages. Fifty
   is enough to show whether the stack transfers or falls over.

`results/transfer.csv`, and a paragraph in the README that says plainly what synthetic evaluation does
and does not prove. Same closing discipline as X-World.

---

## PART 9 — Serving, indexing, and cost

Runs on the M4 for the sweep; a rented session only if you want throughput numbers under real
concurrency.

- **Index sweep**: exact (flat) vs HNSW at {M=16, 32} × {efConstruction=200, 400} ×
  {efSearch=32, 64, 128}. Report recall-vs-exact, p95, index build time, and memory. The point is to
  show you know ANN recall is a *tunable loss*, not a free speedup — most people quote HNSW latency
  without ever measuring what it dropped.

  **Do not omit `efConstruction`.** It governs how thoroughly the graph is built, and it is paid once
  at index time rather than per query. A graph built at `efConstruction=40` has a recall ceiling that
  **no `efSearch` value can recover** — you will sweep `efSearch` up to 512, watch latency triple,
  see recall plateau below exact, and conclude ANN is worse than it is. The two parameters are not
  interchangeable and the failure looks identical to a bad model. Report build time alongside, since
  that is what high `efConstruction` actually costs.

- **Vector compression, as a funnel — not a swap.** The thing the funnel protects is the
  **cross-encoder**, which is a real forward pass per candidate and will dominate your p95. The
  vector stages are dot products over memory-resident arrays — cheap, and they exist to narrow the
  field before the expensive stage, not because rescoring vectors is itself costly. Build a staged
  funnel where each stage is cheap enough to afford the width it consumes:

  | Stage | Representation | Metric | In → out |
  |---|---|---|---|
  | 1 | binary | Hamming | corpus → 1000 |
  | 2 | int8 | dot product | 1000 → 200 |
  | 3 | fp32 | cosine | 200 → 50 |
  | 4 | cross-encoder | — | 50 → 10 |

  Stages 2 and 3 rescore against vectors you already hold in memory — no model forward pass — which
  is why the funnel is cheap and the naive version is not. **Report recall and cumulative latency at
  every stage, not just at the end.** The per-stage table is the entire value of this section: it
  shows which stage is actually losing your recall, and it is the shape of thing a search engineer
  recognizes immediately. If your base model supports Matryoshka embeddings, truncated dimensions
  slot in as an extra early stage or replace stage 2 outright.

  **Say what this section is, honestly.** At 8–12k passages, flat exact search runs in single-digit
  milliseconds and none of this is load-bearing — the widths above are web-scale sizing, and stage 1
  pulling 1000 candidates is a tenth of your entire corpus. Scale them to something proportionate
  (250 → 100 → 50 → 10) and write the real framing into the README: *"the funnel is a demonstration
  of the pattern, benchmarked at a corpus size where exact search would have been fine. Here is the
  per-stage recall/latency table and here is where it would start to matter."* That sentence costs
  you nothing and buys you the reviewer's trust for every other number in the file. Claiming you
  optimized a bottleneck that does not exist at your scale is the fastest way to lose it.
- **Cost**: per-1k-queries for your stack vs a hosted embedding + hosted reranker API, with the
  crossover volume. Directly parallel to X-World's break-even, and it should be the same shape of
  argument: self-hosting wins above __k queries/day, and below that the API is cheaper and you should
  say so.

---

## PART 10 — The bridge to X-World

One day of work, and it's the thing that makes the two projects one story.

Back X-World's runbook/policy lookup tool with X-Recall, then run X-World's frozen eval under four
retrieval conditions:

| Retrieval backing `search_runbooks` | X-World task success | Unsafe writes |
|---|---|---|
| None (policies in the system prompt) | | |
| BM25 | | |
| X-Recall final stack | | |
| Oracle (gold passages injected) | | |

The oracle row is the ceiling and tells you how much of the agent's remaining error is retrieval
versus reasoning. That decomposition — *"__ points of the gap are retrieval, __ are the policy
model"* — is a genuinely rare thing for a candidate to be able to state, and you get it only because
you built both halves.

### The OOD retrieval shock — read this before you believe a drop

X-World's student was SFT'd on trajectories where `search_runbooks` returned results in one specific
shape: a particular header format, a particular ordering, a particular passage length. Swap the
backend and that shape changes — different snippet boundaries after structure-aware chunking, reranked
ordering, different result count. **The student can regress even when retrieval got strictly better,
because the tool-result distribution moved out from under a model that was behavior-cloned on the old
one.** This is the same distribution-shift story as X-World Part 0.5, arriving through the tool
interface instead of the state space, and if you don't anticipate it you will read it as "my
retriever made the agent worse" and spend a week debugging retrieval quality that was never the
problem.

Isolate it in this order:

1. **Format-only control.** Run the *old* retriever's results re-serialized into the *new* format. Any
   drop here is pure interface mismatch — zero retrieval difference, by construction.
2. **Content-only control.** Run the new retriever's results serialized into the *old* format. Any
   drop here is genuinely about which passages came back.
3. If (1) shows the drop, **normalize the serializer** — one formatting function in `retrieval/`,
   imported by both the trajectory collector and the live tool, exactly as `distill/prompt.py` is the
   single template in X-World. This is the cheap fix and usually sufficient.
4. If the mismatch survives normalization, **the real fix is a lightweight round-2 SFT** on
   trajectories collected with the new retriever active. That is X-World Part 10's flywheel with a
   different trigger, so the machinery already exists — and "I re-trained the agent against the new
   retrieval distribution and recovered __ points" is a substantially better story than a clean
   bridge table would have been.

Report the controls, not just the final row. A bridge table where the numbers only went up reads as
less honest than one that shows an interface regression you diagnosed and fixed.

---

## PART 11 — Repo layout

```
xrecall/
├── README.md                  ← results tables at the top, limitations at the bottom
├── pyproject.toml             ← ships as a package (xrecall-bench), torch-free to import
├── Makefile                   ← make corpus | baseline | mine | train-embed | distill-rerank | eval | bench
├── xrecall_bench/
│   ├── corpus.py              ← deterministic generator, provenance-first
│   ├── graph.py               ← service DAG, traversal, entity linking
│   ├── questions.py           ← 8 families, gold passage/answer sets, entity cohorts
│   ├── metrics.py             ← recall@k, nDCG, MRR, citation P/R, abstention P/R
│   └── leaderboard.py         ← scores anything exposing search(query, k)
├── data/
│   ├── corpus/                ← generated passages + provenance table
│   ├── questions_{train,dev,test}.jsonl   ← entity-disjoint cohorts
│   ├── negatives.jsonl        ← mined hard negatives + false-negative log
│   └── teacher_judgments.jsonl
├── retrieval/
│   ├── index.py               ← ONE indexing/search interface: BM25, dense, graph, fused
│   ├── rerank.py
│   ├── decompose.py
│   └── answer.py              ← generation + citation extraction + abstention
├── scripts/
│   ├── build_corpus.py
│   ├── mine_negatives.py
│   ├── train_embed.py
│   ├── collect_judgments.py   ← adapted from X-World's collect_teacher.py
│   ├── train_reranker.py
│   └── bench_index.py
├── eval/run_eval.py           ← the only place metrics are computed
├── results/                   ← chunking.csv, baselines.csv, embed_training.csv, ablation.csv,
│                                transfer.csv, index_sweep.csv, cost.csv, xworld_bridge.csv, plots/
└── tests/
```

**Three files carry the project's integrity:**

- **`retrieval/index.py` exposes one interface for every configuration.** If BM25 and dense are
  scored through different code paths, your ablation table compares harnesses, not retrievers.
- **`eval/run_eval.py` is the only implementation of every metric.** One nDCG, used by training
  checkpoints, the ablation, and the leaderboard alike.
- **`xrecall_bench/corpus.py` owns provenance, and exports exactly one relevance function.**
  `relevant_passages(question) -> set[str]`, expanded through the fact table, imported by the negative
  miner *and* the evaluator *and* the leaderboard. Gold labels come from there and nowhere else. The
  moment one is written by hand, or the miner and the scorer grow separate copies, the free-labels
  property is gone and you won't see it happen.

---

## PART 12 — Cost and schedule

| Item | Cost |
|---|---|
| Corpus + question generation | **$0** |
| Teacher relevance judgments (~2–3k queries × 20 passages, listwise, cached) | ~$10–20 |
| Embedding + reranker training (small models — mostly local on M4) | **$0** |
| One rented GPU session for large-batch contrastive training + throughput bench | ~$10–20 |
| **Total** | **~$20–40** |

Cheaper than X-World, because the models are two orders of magnitude smaller. Measure per-query
judgment cost on 50 queries before the full collection run.

### Schedule — 6 weeks at ~5–6 h/day, shared with DSA, core CS and aptitude

**Calendar reality, stated plainly:** X-World is a 10-week plan started around now (2026-08-08), which
lands it in mid-to-late October. Drives open around October 2026. **These two projects do not both fit
before drives.** Two honest options:

- **Sequential (recommended)** — finish X-World through its Part 6 (GRPO) cut point, start X-Recall,
  and accept that X-Recall's later parts land during drive season. Every phase boundary below is a
  presentable stopping point for exactly this reason.
- **Compressed X-Recall** — run weeks 1–4 only. You get the corpus, the baselines, the fine-tuned
  embeddings, the reranker and the ablation table. That is already a complete, defensible resume line.
  Weeks 5–6 are upside.

| Week | Phase | Presentable if you stop here? |
|---|---|---|
| 1 | Corpus generator, provenance, graph, entity linking, chunking sweep | *yes* — a released retrieval benchmark |
| 2 | 8 question families, gold labels, metrics, entity-disjoint splits, baselines | yes — a benchmark with a leaderboard |
| 3 | Hard-negative mining + bi-encoder fine-tune + forgetting check | yes |
| 4 | Teacher judgments + distilled reranker + **the ablation table** | **yes — strongest cut point** |
| 5 | Graph traversal, decomposition, abstention, grounding metrics | yes |
| 6 | Index/compression sweep, cost, transfer check, X-World bridge, README | complete |

**If you're behind, the order to cut is: decomposition, then the index sweep, then the transfer check.
Never cut the ablation table or the fine-tuning — they are the entire difference between this and a
weekend RAG project.**

---

## PART 13 — Pitfalls, ranked by likelihood of biting you

1. **A corpus that's too easy.** BM25 scores 0.9 nDCG, every subsequent row moves by 0.01, and there is
   no project. Check at the end of week 2, not week 5. The fix is harder near-duplicates.
2. **Grading recall against passage IDs instead of facts (Part 3).** Every duplicate statement of a
   fact becomes a phantom miss, and because restatement is uneven across families, the noise is
   *correlated with the thing you're measuring* — it eats your fine-tuning delta and eats it unevenly.
   This is the highest-cost silent error in the project and it looks exactly like a model that didn't
   improve.
3. **Evaluating the reranker on the negatives it trained on.** Silent, and inflates everything.
   Entity-disjoint cohorts prevent it — if you actually assert them in a test.
4. **Silent embedding truncation.** Small sentence-transformer models routinely cap at 256 or 512
   tokens. If your chunking sweep settles on 1024, the model silently drops the tail of every passage
   — no error, no warning, and the facts at the end of a runbook become unretrievable while your loss
   curve looks perfect. Assert in `index.py` that no tokenized chunk exceeds the base model's
   `max_seq_length`, and re-assert it if you ever change base model, because the limit moves.
5. **Tuning chunking after training starts.** Invalidates every mined negative and every checkpoint.
   Sweep once, freeze, move on.
6. **Splitting a runbook mid-step.** Token-count chunking cuts semantic units and the resulting chunk
   retrieves for nothing. Structural rule in Part 2.
7. **Mining negatives with the model you're training.** You teach it its own blind spots and gains
   collapse after epoch one.
8. **Unfiltered false negatives in training.** Relevant-but-unlabelled passages used as negatives
   actively teach the model the wrong thing. You have provenance — use it, and log the rate. Note this
   is the training-side twin of #2; both are one function over the fact table, and if they disagree
   you are training and grading against different definitions of relevance.
9. **Reporting only the average.** It hides the two families where the interesting components act, and
   it's the tell for a project that wasn't really measured.
10. **Watching contrastive loss instead of dev nDCG.** Loss falls smoothly past the point where
    retrieval quality has already peaked.
11. **Letting an LLM judge into the headline number.** You built provenance specifically so you wouldn't
    need one. Keep family 7's judged column separate and flagged.
12. **Graph traversal in the wrong direction.** Dependents vs dependencies. Write the test with a
    hand-drawn three-node example before you trust a single multi-hop number.
13. **An abstention threshold tuned on the test set.** Tune on dev, report on test, once.
14. **Quoting HNSW latency without its recall loss — or sweeping `efSearch` over a graph built at a low
    `efConstruction`.** ANN recall is a tunable loss; report both columns. And a badly built graph has
    a recall ceiling no query-time parameter can lift, which presents as "ANN is just worse here."
15. **Comparing your fine-tuned model to a *different* off-the-shelf model than your baseline used.**
    Same base checkpoint, before and after, or the delta isn't yours.
16. **Skipping the teacher-vs-gold agreement check** and distilling a reranker from judgments that
    disagree with your own ground truth 25% of the time.
17. **Reading the X-World bridge regression as a retrieval failure** when it's tool-result format
    drift. Run the two controls in Part 10 before touching the retriever.
18. **Letting the corpus generator drift after labels are frozen.** Version it, hash it, and assert the
    hash in `results/`.

---

## PART 14 — Definition of done

- [ ] `corpus.py` is deterministic (same seed → same corpus hash), and every gold label traces to the
      fact table rather than to a hand annotation.
- [ ] Train / dev / test question sets are entity-disjoint, asserted in a test, all 8 families present
      in each.
- [ ] `make corpus && make baseline && make train-embed && make distill-rerank && make eval`
      reproduces the headline from a clean checkout.
- [ ] `results/` holds: chunking sweep, baselines, embed training curves, negative-mining stats with
      false-negative rate, the full cumulative ablation **per family**, transfer check on public data,
      index/compression sweep, cost and crossover volume, and the X-World bridge table.
- [ ] Retrieval metrics and end-to-end metrics are reported side by side everywhere, never one alone.
- [ ] **Relevance is computed fact-level, by one function over the fact table, used identically by the
      negative miner and the evaluator.** Gold-set size and fact-duplication distributions reported per
      family.
- [ ] A test asserts no tokenized chunk exceeds the embedding model's max sequence length.
- [ ] The compression funnel reports recall and cumulative latency **per stage**, and the index sweep
      covers `efConstruction` as well as `efSearch`.
- [ ] The X-World bridge reports the format-only and content-only controls, not just the final row.
- [ ] Citation precision/recall and unsupported-claim rate reported wherever answers are reported.
- [ ] Abstention precision/recall reported **with** false-abstain rate on answerable families.
- [ ] The out-of-domain forgetting delta from embedding fine-tuning is reported, whichever way it went.
- [ ] The teacher-vs-gold agreement rate is reported.
- [ ] `xrecall-bench` installs from a clean checkout and its README carries the leaderboard.
- [ ] README opens with the results tables and closes with honest limitations — "this is a synthetic
      corpus, here is what that does and doesn't prove," and what the transfer check showed.
- [ ] No API keys in git history. No real operational data from any private source, ever.
- [ ] You can explain without notes: bi-encoder vs cross-encoder and why the split exists; why hard
      negatives dominate embedding quality; what a false negative in mining does to training and how
      you filtered them; why recall@k and nDCG measure different failures; **why relevance is
      fact-level and what strict passage-ID grading would have cost you**; why you report per-family
      instead of averages; what your fine-tune cost you out of domain; why RRF beats tuned score
      fusion and what its `k` traded away; the difference between `efConstruction` and `efSearch`;
      what ANN recall loss you accepted and why; why the compression funnel is staged rather than a
      single rescore; where the reranker's latency knee was; and at what query volume self-hosting
      stops being worth it.

**Resume line** — fill every blank from `results/`, never from imagination:

> Built **X-Recall**, a retrieval benchmark and system over a synthetic production-operations corpus
> (__k passages, 8 question families, provenance-derived gold labels, service dependency graph).
> Mined hard negatives with an exact false-negative filter and fine-tuned a bi-encoder — nDCG@10 __ →
> __, recall@20 __ → __ over a BM25/dense hybrid baseline — then distilled a cross-encoder reranker
> from a frontier teacher's listwise judgments for a further __pt. Graph traversal lifted multi-hop
> recall __ → __. End-to-end answer accuracy __% with __% citation precision and __% unsupported
> claims; abstains on out-of-corpus questions at __/__ precision/recall. Served at __ms p95 with int8
> vector compression (__GB → __GB, __pt recall cost); self-hosting beats hosted APIs above __k
> queries/day. Released as `xrecall-bench` with a configuration leaderboard.

Same rule as X-World: almost every clause is a number you measured on a system nobody handed you. One
invented figure turns the whole thing into a liability the first time someone asks how you measured it.

---

## PART 15 — What this adds to the resume, next to X-World

| Recruiter filter | X-World | X-Recall |
|---|---|---|
| Trained a model | SFT + GRPO on a 3B | contrastive bi-encoder + distilled cross-encoder |
| Retrieval / RAG / vector DBs | — | **the whole project** |
| Evaluation design | exact verifier, failure taxonomy | gold labels, IR metrics, per-family ablation |
| Serving and cost | vLLM, quantization, break-even | ANN sweep, vector compression, crossover volume |
| Agents / tool use | **the whole project** | the bridge in Part 10 |
| Knowledge graphs | — | dependency graph + traversal-augmented retrieval |
| Scientific honesty | reward hacking, ablations | forgetting delta, transfer check, teacher disagreement |
| Reusable artifact | `xworld-env` | `xrecall-bench` |

Together they cover post-training, retrieval, agents, evaluation and serving — in one domain, with
numbers for each. Your three live products cover the product-engineering half. That is a complete
applied-AI resume, and there is no third project you need.

**The line to lead with when someone asks what you've built:** *"I built a synthetic operations
environment, distilled a frontier model's tool-use into a 3B that runs on my laptop, then built and
trained the retrieval stack that agent searches with — and I can tell you how many points of its task
success come from each."*
