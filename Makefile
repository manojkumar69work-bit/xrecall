.PHONY: install test corpus chunking attack baseline mine ood train-embed train-embed-gentle graph graph-sweep judgments rerank-pairs distill-rerank eval bench bridge clean

install:
	pip install -e ".[retrieval,train,distill,dev]"

test:
	pytest -q

# Part 2 — generate the corpus + fact table, write results/corpus_hash.json
corpus:
	python -m scripts.build_corpus

# Part 2 — {256,512,1024} x {0,15%} + structure-aware. Run once, freeze the winner.
chunking:
	python -m scripts.build_corpus --chunking-sweep

# Part 3 / pitfall 2 — attack the gold-label definition BEFORE spending anything on training.
# Scores one fixed retrieval run under fact-level and strict passage-ID gold, per family. Exits
# non-zero if the corpus does not restate facts enough for fact-level relevance to matter.
attack:
	python -m scripts.attack_relevance --corpus data/corpus --out results

# Part 5 — BM25, off-the-shelf dense, hybrid RRF. Freeze before training anything. Writes
# results/baselines.csv and exits non-zero if hybrid is already near-ceiling, which would mean the
# corpus is too easy to train on and Part 2 needs harder near-duplicates.
# --retrieval-only is required until an answerer exists: retrieval and end-to-end are supposed to be
# reported side by side, and the flag is what stops a half table being read as the whole one.
baseline:
	python -m eval.run_eval --configs bm25,dense_base,hybrid_rrf --split dev --retrieval-only

# Part 5 — hard negatives from the BASELINE hybrid, fact-level false-negative filter
mine:
	python -m scripts.mine_negatives

# Part 5 — contrastive fine-tune; watch dev nDCG per epoch, not loss. Sweeps batch size (in-batch
# negatives make it a difficulty knob), scores every epoch through eval/run_eval.py, promotes the
# dev winner to the path `dense_ft` reads, and checks for catastrophic forgetting on `make ood`.
train-embed:
	python -m scripts.train_embed

# Same sweep, duty-cycled: --throttle idles a fraction of each step and --cooldown rests between
# epochs, so a laptop stops heat-soaking into a clock-throttle that would make the late legs of the
# sweep slow for reasons unrelated to batch size. Identical batches, seed and gradients; ~1.5x
# wall-clock. Every finished epoch is journalled either way, so a killed run resumes where it died.
train-embed-gentle:
	python -m scripts.train_embed --gentle

# Public BEIR sets for the forgetting check (Part 5) and the transfer check (Part 10). Downloads
# into data/ood/, which is gitignored — data/ood/*/meta.json records which version was fetched.
ood:
	python -m scripts.fetch_ood scifact

# Part 7 — graph traversal against its own baseline, on dev. NOT an ablation row: the cumulative
# `plus_graph` sits on top of the reranker, so this pair is what isolates the component. Prints the
# per-family delta and the graph gate — traversal must move multi_hop_dependency and
# temporal_change and leave the rest flat; if it moves most of them, the restriction is leaking.
graph:
	python -m eval.run_eval --configs hybrid_rrf,hybrid_rrf_graph --split dev --retrieval-only \
		--out graph_diagnostic.csv

# Part 7 — the sweep that decides what to CALL the graph row. hops=0 restricts to the question's
# entities without walking anything, so it is a pure structured entity filter; every hops>0 row is
# that filter plus traversal. If the hops=0 row carries the whole gain, the honest name for this
# component is "entity filtering" and the README says so instead of "graph traversal".
graph-sweep:
	python -m eval.run_eval --configs hybrid_rrf,hybrid_rrf_graph --split dev --retrieval-only \
		--graph-sweep --out graph_sweep.csv

# Part 6 — teacher listwise judgments (runs the gold-agreement check on 100 queries first)
judgments:
	python -m scripts.collect_judgments

# Part 6 — the reranker's training set, before any training. Turns the listwise judgments into
# pairs weighted by how much swapping each would move nDCG@10, and gates on the one number that
# decides whether a distilled reranker can help at all: the share of pair weight where the teacher
# disagreed with the retriever. At 0% the best possible student reproduces the bi-encoder and
# `plus_rerank` is a flat ablation row before a step of training. Writes results/rerank_pairs.{csv,md}.
rerank-pairs:
	python -m scripts.train_reranker --pairs-only

# Part 6 — cross-encoder distilled from those judgments
distill-rerank:
	python -m scripts.train_reranker

# Parts 3/7 — the cumulative ablation, per family, on the frozen test cohort
eval:
	python -m eval.run_eval --split test --ablation

# Part 9 — HNSW sweep (M x efConstruction x efSearch) + the compression funnel
bench:
	python -m scripts.bench_index

# Part 10 — X-World bridge, including the format-only and content-only controls
bridge:
	python -m scripts.bridge_xworld

clean:
	find . -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache
