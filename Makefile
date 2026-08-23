.PHONY: install test corpus chunking attack baseline mine ood train-embed judgments distill-rerank eval bench bridge clean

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

# Part 5 — contrastive fine-tune; watch dev nDCG per epoch, not loss
train-embed:
	python -m scripts.train_embed

# Public BEIR sets for the forgetting check (Part 5) and the transfer check (Part 10). Downloads
# into data/ood/, which is gitignored — data/ood/*/meta.json records which version was fetched.
ood:
	python -m scripts.fetch_ood scifact

# Part 6 — teacher listwise judgments (runs the gold-agreement check on 100 queries first)
judgments:
	python -m scripts.collect_judgments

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
