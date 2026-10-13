.PHONY: install test corpus chunking attack baseline mine ood train-embed train-embed-gentle train-embed-step train-progress graph graph-sweep judgments-check judgments rerank-pairs distill-rerank distill-rerank-step rerank-sweep tune-abstention eval transfer bench bridge clean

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

# Same sweep again, one epoch per invocation, AND duty-cycled. The journal and the
# fingerprint are the full sweep's, so each run continues where the last one stopped and the run
# that finishes the ninth epoch promotes the winner and writes results/embed_training.csv. Every
# run before that writes nothing but the journal, on purpose: batch size is a column here, and a
# table built from the legs that finished first is a sweep that appears to have found nothing at 64.
#
# --gentle AND --stop-after, which looks redundant and is not. The two knobs answer different
# halves of the same problem: --stop-after bounds how long the machine is asked to work, and
# --throttle bounds how hard it is asked to work while it does. Dropping the throttle on the
# theory that a short burst cannot heat-soak was tried on 2026-09-05 and measured, and the burst
# heat-soaks about eight minutes in:
#
#   step  1   2.6s/step        step 46  13.6s/step
#   step 23   4.4s/step        step 59  23.0s/step average, ~56s/step instantaneous
#
# Monotonic, still climbing at 44% of one epoch, and NOT memory — free RAM went 14% -> 26% -> 18%
# across those same samples while the step time only ever rose. A throttled epoch holds ~3.9s/step
# to the end and finishes in about nine minutes; the unthrottled one was extrapolating past
# seventy. The 1.5x the throttle costs on paper buys back a 20x it prevents in practice.
#
# No --threads, and that one was measured too. torch takes 4 threads by default on this M4, which
# is exactly its performance-core count; --threads max raises it to 10 by adding the six
# efficiency cores, and every parallel op then waits on the slowest of them. The fine-tune runs on
# MPS regardless: CPU threads were never the bottleneck they looked like, and raising them only
# brought the decay forward. Left at the default, which is the fast setting here.
#
# -u because this target's whole point is being watched: piped to a log or a tee, block-buffered
# stdout hides the progress line until the process exits, which looks exactly like a stall.
train-embed-step:
	python -u -m scripts.train_embed --gentle --stop-after 1

# Where the sweep is, without training anything. Reads the journal under the same fingerprint the
# trainer computes, so an experiment this reports as 0/9 is one the trainer would also start over —
# which is the case worth knowing about before spending an evening on it.
train-progress:
	python -m scripts.train_embed --status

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

# Part 6 — the gold-agreement gate on its own: 100 queries, writes results/teacher_agreement.{csv,md}
# and not one judgment. It is per-TEACHER, so run it again for any model or provider you are
# thinking of swapping in — an agreement rate collected from glm says nothing about qwen.
judgments-check:
	python -m scripts.collect_judgments --provider cavoti --model glm-5.3-flash --check-only

# Part 6 — teacher listwise judgments (runs the gold-agreement check on 100 queries first).
# The provider and model are spelled out rather than left to the script's defaults, because this
# line is the record of what produced data/teacher_judgments.jsonl. Resume is the output file, so
# re-running after a provider outage picks up the queries it missed.
judgments:
	python -m scripts.collect_judgments --provider cavoti --model glm-5.3-flash

# Part 6 — the reranker's training set, before any training. Turns the listwise judgments into
# pairs weighted by how much swapping each would move nDCG@10, and gates on the one number that
# decides whether a distilled reranker can help at all: the share of pair weight where the teacher
# disagreed with the retriever. At 0% the best possible student reproduces the bi-encoder and
# `plus_rerank` is a flat ablation row before a step of training. Writes results/rerank_pairs.{csv,md}.
rerank-pairs:
	python -m scripts.train_reranker --pairs-only

# Part 6 — cross-encoder distilled from those judgments. Re-checks the agreement gate on the
# families that train (synthesis is excluded — see EXCLUDED_FAMILIES in the script), trains, scores
# every epoch on dev through eval/run_eval.py, and promotes the dev winner to checkpoints/reranker,
# where `plus_rerank` reads it. Writes results/rerank_training.{csv,md,json} once the last epoch
# lands. Journalled per epoch, so a killed run resumes rather than restarts.
distill-rerank:
	python -u -m scripts.train_reranker

# The same, one epoch per invocation and duty-cycled, for the same heat-soak reason as
# `train-embed-step`: --gentle bounds how hard, --stop-after bounds how long. Run it until the
# last epoch promotes.
distill-rerank-step:
	python -u -m scripts.train_reranker --gentle --stop-after 1

# Part 6 — the latency table: rerank depth {0, 10, 25, 50} x nDCG@10 x p95, on dev, with the
# off-the-shelf MS MARCO control at every depth. hybrid_rrf_ft is in the list so the depth-0 rows
# have their identity check: each must equal it exactly, or the run exits non-zero.
rerank-sweep:
	python -u -m eval.run_eval --configs hybrid_rrf_ft,plus_rerank,plus_rerank_msmarco --split dev \
		--retrieval-only --rerank-sweep --out rerank_sweep.csv

# Part 8 — the abstention threshold, tuned ONCE on dev against the final stack (pitfall 13) and
# written to results/abstention.json, which `make eval` refuses to run without.
tune-abstention:
	python -u -m eval.run_eval --configs plus_graph --split dev --tune-abstention \
		--out abstention_dev.csv

# Parts 3/7/8 — the cumulative ablation, per family, on the frozen test cohort: retrieval and
# end-to-end side by side. Every built row; decomposition is not built (it is on the cut list)
# and the run names it as missing.
eval:
	python -u -m eval.run_eval --split test --ablation

# Phase D — the ladder zero-shot on public BEIR sets (fetched by `make ood` / scripts.fetch_ood).
# No graph row: public corpora have no service graph. Writes results/transfer.{csv,md}.
transfer:
	python -m scripts.fetch_ood scifact nfcorpus fiqa
	python -u -m scripts.transfer

# Part 9 — HNSW sweep (M x efConstruction x efSearch) + the compression funnel
bench:
	python -u -m scripts.bench_index
	python -m scripts.cost

# Part 10 — X-World bridge, including the format-only and content-only controls
bridge:
	python -m scripts.bridge_xworld

clean:
	find . -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache
