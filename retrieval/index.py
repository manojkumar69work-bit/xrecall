"""ONE indexing and search interface for every configuration: BM25, dense, graph, fused.

This file carries the project's integrity. If BM25 and dense are scored through different code
paths — different chunk handling, different normalization, different top-k truncation — then
the ablation table in Part 7 compares harnesses, not retrievers, and every row of it is
uninterpretable. Every config below is the same class with different components enabled.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

from retrieval import rerank
from xrecall_bench import graph

CONFIGS = (
    "bm25",
    "dense_base",        # off-the-shelf checkpoint — the SAME base as the fine-tune (pitfall 15)
    "dense_ft",
    "hybrid_rrf",
    "hybrid_rrf_ft",
    "plus_rerank",
    "plus_graph",
    "plus_decompose",
)

# Not ablation rows. The ladder measures each component ON TOP OF everything below it, which is
# the number that matters and also the number that cannot isolate anything: `plus_graph` will
# differ from `plus_rerank` by the graph AND by whatever the reranker left for the graph to find.
# These names run one component against its own immediate baseline instead, so the falsification
# test the graph layer exists to survive — it must move `multi_hop_dependency` and
# `temporal_change` and leave the other families flat, or it is leaking — has a clean pair to
# compare. They are kept in a separate tuple so nothing can put one in `results/ablation.csv` and
# have it read as a cumulative row.
#
# `plus_rerank_msmarco` is the reranker's control, in the same spirit: `plus_rerank` with the
# distilled checkpoint swapped for an off-the-shelf MS MARCO cross-encoder and nothing else
# changed. It answers "was collecting judgments worth it", which an ablation ladder cannot.
DIAGNOSTIC_CONFIGS = (
    "hybrid_rrf_graph",
    "hybrid_rrf_ft_graph",
    "plus_rerank_msmarco",
)

# Rows that exist in the ladder and whose component was never built. Decomposition is the first
# item on the roadmap's cut list; `--ablation` scores every other row and names this one as
# missing, rather than either refusing the whole table or quietly printing a shorter one.
UNBUILT_CONFIGS = ("plus_decompose",)

# RRF is not parameter-free, and saying so is the point. k=60 is conventional: small k weights
# the first few positions heavily (precision), large k flattens toward a union of the candidate
# lists (recall). Tune on dev ONCE, freeze, and report the value — "60, because it's the
# default" is an acceptable answer only if you know what it traded away.
RRF_K = 60

# Every component retrieves to this depth before fusion, and every config truncates to the
# caller's k only at the very end. One number, applied identically, for the same reason the whole
# file exists: if BM25 fed 100 candidates into the fusion and dense fed 1000, the RRF row would
# be reporting a difference in candidate depth as a difference in retrieval.
#
# It must exceed the largest k any caller asks for (20 for recall@20, 100 for reranking in Part 6)
# by enough that fusion has something to reorder, and it must not be so deep that the reranker's
# cost is set by a number nobody chose. 200 is that compromise, and it is frozen here rather than
# passed in so no config can quietly get a deeper funnel than another.
CANDIDATE_DEPTH = 200

# The off-the-shelf dense baseline. Pitfall 15: this is the SAME checkpoint the Part 5 fine-tune
# starts from, so `dense_base` -> `dense_ft` is a measurement of the fine-tuning and not of a
# model swap. Changing it invalidates both rows, and `_assert_no_truncation` has to re-run because
# the sequence limit moves with the checkpoint.
#
# bge-small-en-v1.5 and not all-MiniLM-L6-v2, for one reason: MiniLM caps at 256 tokens, and the
# Part 2 chunking grid asks for 256/512/1024. Two thirds of the sweep would have been unencodable,
# so "chunk size dominates retrieval more than model choice" would have been a claim about a grid
# the encoder never allowed. bge-small is the same size class (384 dims, 33M params) with a 512
# limit, which makes the 256 and 512 rows real; 1024 is out of reach for any small encoder and the
# chunking table says so rather than omitting the row.
BASE_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Where the Part 5 fine-tune writes its winning checkpoint. `dense_ft` and `hybrid_rrf_ft` are
# `dense_base` and `hybrid_rrf` with this path swapped in for BASE_EMBED_MODEL and nothing else
# changed — same component class, same cosine scoring, same fusion, same candidate depth — so the
# delta between those rows is the fine-tune (pitfall 15). It is a local directory rather than a hub
# id on purpose: the row has to name a checkpoint that exists on this machine and was produced by
# this repo's training script, not one that could be re-pulled and quietly differ.
FT_EMBED_MODEL = "checkpoints/bge-small-en-v1.5-ft"

# bge asks for an instruction prefix on the QUERY side only — passages are embedded bare. Skipping
# it costs a few points of nDCG, and applying it to passages too costs more; either mistake would
# land inside the `dense_base` row and be read as the model being weak on this corpus. Keyed by
# checkpoint family so a model swap cannot silently keep the wrong prefix.
QUERY_PREFIXES = {
    "bge": "Represent this sentence for searching relevant passages: ",
}


def query_prefix(model_name: str) -> str:
    """The instruction prefix this checkpoint expects on queries, or "" if it expects none."""
    name = model_name.lower()
    for family, prefix in QUERY_PREFIXES.items():
        if family in name:
            return prefix
    return ""

# Identifiers are the retrieval targets here — `checkout-api`, `ALT-701`, `kv/db/primary`,
# `highlatencyp99{service="catalog-api"}`. A tokenizer that split on every hyphen would turn
# `checkout-api` and `checkout-cache` into overlapping bags and destroy exactly the distinction
# the near-duplicate family is built to test, so hyphenated compounds survive whole. Their parts
# are emitted too: a question asking about "the checkout team" has to be able to match
# `checkout-api` on something.
_WORD = re.compile(r"[a-z0-9_.]+(?:-[a-z0-9_.]+)*")


def tokenize(text: str) -> list[str]:
    """The ONE lexical tokenizer: BM25 indexing, BM25 querying, and any lexical diagnostic.

    Not the embedding tokenizer — that belongs to the checkpoint and is only ever used to check
    for truncation. Keeping the lexical one here means a chunking or corpus change can never
    tokenize the index and the query differently.
    """
    out: list[str] = []
    for match in _WORD.findall(text.lower()):
        out.append(match)
        if "-" in match:
            out.extend(part for part in match.split("-") if part)
    return out


class TruncationError(AssertionError):
    """Raised when a chunk would be silently truncated by the encoder. See pitfall 4."""


@dataclass
class IndexConfig:
    chunking: dict           # the frozen winner of the Part 2 sweep
    embed_model: str | None
    use_bm25: bool = True
    use_dense: bool = True
    use_graph: bool = False
    # Graph knobs. Query-time configuration, never read off the question: see
    # `graph.traversal_augmented` for why `Question.hops` and `Question.entity_ids` are the answer
    # key. Two hops because the corpus is built so that a two-hop answer differs from the one-hop
    # answer (`test_every_cohort_has_genuine_two_hop_questions`), and one hop would make the
    # graph row a measurement of nothing.
    graph_hops: int = graph.DEFAULT_HOPS
    graph_direction: str = graph.BOTH_DIRECTIONS
    rrf_k: int = RRF_K
    # The Part 6 stage. Off unless a config names a checkpoint; `rerank_depth` 0 keeps the
    # checkpoint named but runs nothing, which is the sweep's identity row.
    rerank_model: str | None = None
    rerank_depth: int = rerank.RERANK_DEPTH
    # Weight of the reranker's vote against the retriever's in the head (`rerank.fuse_with_
    # retriever`); None replaces the head with the reranker's order, which is the first run.
    rerank_fusion_weight: float | None = rerank.RERANK_FUSION_WEIGHT
    # Where dense vectors are cached. Keyed by checkpoint + corpus hash + chunking hash, so a
    # corpus regeneration or a chunk-size change can never be scored against stale vectors.
    cache_dir: str = "indexes"

    def components(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, on in (
                ("bm25", self.use_bm25),
                ("dense", self.use_dense),
                ("graph", self.use_graph),
                ("rerank", self.rerank_model is not None and self.rerank_depth > 0),
            )
            if on
        )


def config_for(name: str, chunking: dict, *, embed_model: str | None = None,
               rerank_model: str | None = None) -> IndexConfig:
    """The named configs of the ablation, in one place, so `--configs bm25,dense_base,hybrid_rrf`
    on the command line and the `--ablation` sequence cannot drift apart.

    `rerank_model` overrides the distilled checkpoint, for the one caller that needs it: the Part 6
    trainer scoring each epoch on dev. It is refused on the control row, whose whole meaning is
    which checkpoint it runs.
    """
    if name not in CONFIGS and name not in DIAGNOSTIC_CONFIGS:
        raise ValueError(
            f"unknown config {name!r}; ablation rows: {', '.join(CONFIGS)}; "
            f"diagnostics: {', '.join(DIAGNOSTIC_CONFIGS)}"
        )
    model = embed_model or BASE_EMBED_MODEL
    if name == "bm25":
        return IndexConfig(chunking, embed_model=None, use_bm25=True, use_dense=False)
    if name == "dense_base":
        return IndexConfig(chunking, embed_model=model, use_bm25=False, use_dense=True)
    if name == "hybrid_rrf":
        return IndexConfig(chunking, embed_model=model, use_bm25=True, use_dense=True)
    if name in ("dense_ft", "hybrid_rrf_ft"):
        checkpoint = embed_model or FT_EMBED_MODEL
        _assert_fine_tune_is_real(name, checkpoint)
        return IndexConfig(chunking, embed_model=checkpoint,
                           use_bm25=(name == "hybrid_rrf_ft"), use_dense=True)
    if name == "hybrid_rrf_graph":
        return IndexConfig(chunking, embed_model=model, use_bm25=True, use_dense=True,
                           use_graph=True)
    if name == "hybrid_rrf_ft_graph":
        checkpoint = embed_model or FT_EMBED_MODEL
        _assert_fine_tune_is_real(name, checkpoint)
        return IndexConfig(chunking, embed_model=checkpoint, use_bm25=True, use_dense=True,
                           use_graph=True)
    if name in ("plus_rerank", "plus_graph", "plus_rerank_msmarco"):
        # The ladder is cumulative: the reranker sits on the fine-tuned hybrid, and the graph row
        # is that same stack with traversal widening the pool the reranker is handed. So
        # `plus_graph` at rerank depth 0 is exactly `hybrid_rrf_ft_graph`, and the sweep checks it.
        checkpoint = embed_model or FT_EMBED_MODEL
        _assert_fine_tune_is_real(name, checkpoint)
        if name == "plus_rerank_msmarco":
            if rerank_model is not None:
                raise ValueError("plus_rerank_msmarco is the off-the-shelf control; its checkpoint "
                                 "is the point of the row and cannot be overridden")
            reranker = rerank.MSMARCO_CROSS_ENCODER
        else:
            reranker = rerank_model or rerank.FT_RERANK_MODEL
            _assert_reranker_is_real(name, reranker)
        return IndexConfig(chunking, embed_model=checkpoint, use_bm25=True, use_dense=True,
                           use_graph=(name == "plus_graph"), rerank_model=reranker)
    raise NotImplementedError(
        f"config {name!r} is a later part of the ablation and its component does not exist yet: "
        "plus_decompose needs retrieval/decompose.py, which is on the roadmap's cut list. "
        "Returning a silently-degraded config here would put a row in the ablation table that "
        "claims a component ran when it did not."
    )


def _assert_reranker_is_real(name: str, checkpoint: str) -> None:
    """The `_assert_fine_tune_is_real` of Part 6, for the same two silent failures.

    The bare backbone has a randomly initialised scoring head, so a row run on it would rank by
    noise and read as "distillation did nothing". The MS MARCO model is a trained reranker — under
    `plus_rerank` it would be the control wearing the treatment's name.
    """
    if checkpoint in (rerank.BASE_CROSS_ENCODER, rerank.MSMARCO_CROSS_ENCODER):
        raise ValueError(
            f"config {name!r} was handed {checkpoint!r}, which is not the distilled reranker. The "
            f"backbone's head is untrained, and the MS MARCO model is the control row "
            f"(plus_rerank_msmarco). Pass the checkpoint scripts/train_reranker.py wrote."
        )
    if not Path(checkpoint).is_dir():
        raise FileNotFoundError(
            f"config {name!r} needs the Part 6 reranker at {checkpoint!r} and there is no such "
            "directory. Run `make distill-rerank`. Deliberately not a fallback to no reranking: "
            "that row would be `hybrid_rrf_ft` under a name claiming a reranker ran."
        )


def _assert_fine_tune_is_real(name: str, checkpoint: str) -> None:
    """A `*_ft` row must be scored against a checkpoint that was actually trained.

    Both failures this guards are silent and both produce a plausible number. Falling back to
    BASE_EMBED_MODEL when the checkpoint is missing would emit a `dense_ft` row identical to
    `dense_base` and read as "fine-tuning did nothing" — the most expensive wrong conclusion
    available in this project, because it is also a result someone might believe. Accepting the
    base checkpoint under an `_ft` name does the same thing on purpose.

    So: no fallback, no default-to-base, and the error says which command produces the file.
    """
    if checkpoint == BASE_EMBED_MODEL:
        raise ValueError(
            f"config {name!r} was handed the base checkpoint {checkpoint!r}. That row would be "
            f"identical to dense_base while claiming to measure the fine-tune. Pass the trained "
            f"checkpoint, or score dense_base if that is what you meant."
        )
    if not Path(checkpoint).is_dir():
        raise FileNotFoundError(
            f"config {name!r} needs the Part 5 fine-tune at {checkpoint!r} and there is no such "
            "directory. Run `make train-embed` (or pass --embed-model to score a specific epoch). "
            "This is deliberately not a fallback to the base checkpoint: that would put a row in "
            "the ablation table claiming a fine-tune ran when none did."
        )


class Index:
    """Build once, search many. Exposes `search(query, k)` so leaderboard.py can score it."""

    def __init__(self, corpus, config: IndexConfig):
        self.corpus = corpus
        self.config = config
        if not config.components():
            raise ValueError("an Index with no components enabled retrieves nothing")
        if config.use_graph and not (config.use_bm25 or config.use_dense):
            raise ValueError(
                "use_graph restricts the pool the other components rank; it scores nothing itself, "
                "so on its own it has nothing to rank with. Enable bm25 or dense."
            )
        # The corpus chunks itself at load time, so a config claiming a different chunking than the
        # passages were actually built with would mislabel every row it produces.
        if _chunking_key(config.chunking) != _chunking_key(corpus.chunking):
            raise ValueError(
                f"config chunking {config.chunking} != corpus chunking {corpus.chunking}; "
                "the passages were built by the corpus, not by this index"
            )

        self.passage_ids: list[str] = sorted(corpus.passages)
        self.texts: list[str] = [corpus.passages[pid].text for pid in self.passage_ids]

        self._graph = (
            _GraphComponent(corpus, self.passage_ids,
                            hops=config.graph_hops, direction=config.graph_direction)
            if config.use_graph else None
        )
        self._bm25 = _BM25Component(self.texts) if config.use_bm25 else None
        # Loaded only when it will run. A depth-0 row must not pay a model load it never uses, and
        # its latency column must not contain one.
        self._reranker = (
            rerank.CrossEncoderReranker(config.rerank_model)
            if config.rerank_model is not None and config.rerank_depth > 0 else None
        )
        self._search_seconds: list[float] = []
        self._dense = None
        if config.use_dense:
            self._dense = _DenseComponent(
                self.texts,
                model_name=config.embed_model or BASE_EMBED_MODEL,
                cache_key=self._cache_key(),
                cache_dir=Path(config.cache_dir),
                # Checked BEFORE the corpus is encoded, not after: encoding first would spend the
                # embedding pass and write a vector cache that the check is about to reject, and a
                # cached-then-rejected run is one `git stash` away from being scored anyway.
                precheck=self._assert_no_truncation,
            )

    # ── integrity checks ──────────────────────────────────────────────────────────────
    def _cache_key(self) -> str:
        h = hashlib.sha256()
        h.update((self.config.embed_model or "").encode())
        h.update(self.corpus.hash().encode())
        h.update(self.corpus.chunking_hash().encode())
        return h.hexdigest()[:16]

    def _assert_no_truncation(self, dense=None) -> None:
        """No tokenized chunk may exceed the embedding model's max_seq_length.

        Pitfall 4, and it is silent: small sentence-transformer models routinely cap at 256 or
        512 tokens. If the chunking sweep settled on 1024, the model drops the tail of every
        passage — no error, no warning — and facts at the end of a runbook become unretrievable
        while the loss curve looks perfect.

        Re-assert on any base-model change; the limit moves. This is not theoretical: it caught 57
        truncated passages the first time it ran, because the chunker's chars-per-token estimate was
        the English-prose 4 and this corpus tokenizes at 2.81.
        """
        dense = dense or self._dense
        limit, lengths = dense.token_lengths(self.texts)
        over = [
            (pid, n) for pid, n in zip(self.passage_ids, lengths) if n > limit
        ]
        if over:
            over.sort(key=lambda row: -row[1])
            worst = ", ".join(f"{pid} ({n} tokens)" for pid, n in over[:5])
            raise TruncationError(
                f"{len(over)} of {len(self.texts)} passages exceed max_seq_length={limit} for "
                f"{dense.model_name}: {worst}. Every one loses its tail silently. Either reduce "
                "corpus.CHARS_PER_TOKEN / the chunk size, or move to a longer-context encoder — do "
                "not proceed and report the numbers."
            )
        dense.audit = {
            "max_seq_length": limit,
            "max_passage_tokens": max(lengths) if lengths else 0,
            "passages_checked": len(lengths),
        }

    # ── search ────────────────────────────────────────────────────────────────────────
    def search(self, query: str, k: int) -> list[str]:
        """Retrieve through whichever components this config enables, fused by RRF."""
        return [pid for pid, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k: int) -> list[tuple[str, float]]:
        """Same path as `search`, keeping the fused score. Part 6's reranker and the abstention
        threshold both need a score, and they must not get it from a second code path.

        With the graph enabled this runs the SAME components twice over one score vector — once
        over the whole corpus, once restricted to the traversed pool — and fuses the two runs by
        the same RRF. Scoring once and slicing twice is not an optimization detail: if the
        restricted run recomputed its own scores, the graph row would be one query encode and one
        BM25 pass more expensive than the row above it in the table, and part of the p95 the
        latency sweep attributes to the graph would be arithmetic nobody needed.
        """
        started = time.perf_counter()
        fused = self._retrieve(query)
        if self._reranker is not None:
            # Scores across the boundary are on two scales — cross-encoder logits for the reranked
            # head, fused RRF for the tail — and nothing may compare one to the other. The head is
            # all an abstention threshold on a rerank row should ever read.
            depth = self.config.rerank_depth
            head = self._reranker.rerank(
                query, [(pid, self.corpus.passages[pid].text) for pid, _ in fused[:depth]], depth)
            if head and self.config.rerank_fusion_weight is not None:
                head = rerank.fuse_with_retriever(
                    [pid for pid, _ in fused[:depth]], head,
                    weight=self.config.rerank_fusion_weight, k=self.config.rrf_k)
            fused = head + fused[depth:]
        self._search_seconds.append(time.perf_counter() - started)
        return fused[:k]

    def _retrieve(self, query: str) -> list[tuple[str, float]]:
        """The fused candidate list, to CANDIDATE_DEPTH, before any reranking."""
        scored = [(component, component.scores(query)) for component in self._retrievers()]
        flat = self._fuse([self._rank(c, s) for c, s in scored])
        if self._graph is None:
            return flat

        rows = self._graph.rows_for(query)
        if not rows:
            # The question named no service, so there is nothing to traverse. The flat run,
            # unchanged, is the answer — and RRF over one ranking preserves its order exactly, so
            # returning it here rather than fusing it with an empty list is the same result by a
            # shorter road. Treating the empty pool as an empty candidate list instead would make
            # the graph config retrieve NOTHING on every policy question.
            return flat

        restricted = self._fuse([self._rank(c, s, restrict=rows) for c, s in scored])
        # Union, not replacement. Restriction alone throws away everything the graph did not
        # reach, which is most of the corpus and — for the policy clause a family-3 question also
        # needs, which names no service at all — sometimes part of the answer.
        return rrf([[pid for pid, _ in flat], [pid for pid, _ in restricted]],
                   k=self.config.rrf_k)

    def _retrievers(self) -> list:
        """The components that actually score, in a fixed order. The graph is not one of them."""
        return [c for c in (self._bm25, self._dense) if c is not None]

    def _rank(self, component, scores, *, restrict: set[int] | None = None):
        return self._to_ids(
            _top_indices(scores, CANDIDATE_DEPTH, floor=component.floor, restrict=restrict)
        )

    def _fuse(self, rankings: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
        if len(rankings) == 1:
            return rankings[0]
        return rrf([[pid for pid, _ in ranking] for ranking in rankings], k=self.config.rrf_k)

    def _to_ids(self, scored: list[tuple[int, float]]) -> list[tuple[str, float]]:
        return [(self.passage_ids[i], score) for i, score in scored]

    def describe(self) -> dict:
        """What a results row has to record about the retriever that produced it."""
        fusing = [c for c in self.config.components() if c != "rerank"]
        return {
            "components": list(self.config.components()),
            "embed_model": self.config.embed_model,
            "rrf_k": self.config.rrf_k if len(fusing) > 1 else None,
            "candidate_depth": CANDIDATE_DEPTH,
            "passages": len(self.passage_ids),
            "chunking": dict(self.config.chunking),
            "query_prefix": bool(self._dense and self._dense.query_prefix),
            **(self._dense.audit if self._dense else {}),
            # Called after the run in eval/run_eval.evaluate, so the graph counters describe the
            # queries that produced the row rather than an empty index.
            **(self._graph.stats() if self._graph else {}),
            # Named even at depth 0, so the identity row of the sweep says which checkpoint it is
            # the identity row FOR.
            "rerank_model": self.config.rerank_model,
            "rerank_depth": self.config.rerank_depth if self.config.rerank_model else None,
            "rerank_fusion_weight": (self.config.rerank_fusion_weight
                                     if self.config.rerank_model else None),
            **(self._reranker.describe() if self._reranker else {}),
            # Per-query wall time of the whole search, and of the rerank stage inside it. p95, not
            # the mean: the spec's sweep is a tail-latency table.
            "search_p95_ms": _p95_ms(self._search_seconds),
            "rerank_p95_ms": _p95_ms(self._reranker.seconds) if self._reranker else None,
        }


def _p95_ms(seconds: list[float]) -> float | None:
    """Nearest-rank 95th percentile in milliseconds, or None before anything was timed."""
    if not seconds:
        return None
    ordered = sorted(seconds)
    return round(1000 * ordered[math.ceil(0.95 * len(ordered)) - 1], 2)


# --------------------------------------------------------------------------------------
# Components. Each exposes `scores(query)` — one score per passage row, in row order — and a
# `floor` below which a score means "no match at all". Ranking and truncation are NOT theirs:
# `_top_indices` does that for every component identically, which is what makes the tie-break
# and the candidate depth impossible to get differently right in two places. Returning scores
# rather than a ranking is also what lets the graph restriction re-rank the same vector instead
# of paying for a second pass.
# --------------------------------------------------------------------------------------

class _GraphComponent:
    """The graph layer, wired in as a restriction on the candidate pool.

    It scores nothing. It decides which rows the real components are allowed to rank, they rank
    that pool with the same BM25 and the same query encoder, and `Index.search_scored` fuses the
    result with the flat run. That is the whole reason `use_graph` is a flag on `Index` rather
    than a wrapper around it: a graph row with its own retrieval path would put a second harness
    in the ablation table, and the difference between two rows would stop being the component.
    """

    def __init__(self, corpus, passage_ids: list[str], *, hops: int, direction: str):
        self.catalog = corpus.catalog
        self.hops = hops
        self.direction = direction
        self._row_of = {pid: row for row, pid in enumerate(passage_ids)}
        # The entity links were resolved once, by the corpus, with the same `link_entities` this
        # class resolves questions with. Re-linking the passages here would let the pool be built
        # from a different notion of "mentions" than the one the corpus recorded.
        self._passage_index = graph.build_passage_index(
            {pid: passage.entity_ids for pid, passage in corpus.passages.items()}
        )
        # Accumulated across the run and reported through `Index.describe()`. Two numbers decide
        # whether the graph row can be read at all: how often the restriction FIRED (a question
        # naming no service is a no-op, and a row where that was most of the split is a row about
        # a component that mostly did not run), and how much it actually RESTRICTED (a pool that
        # is 90% of the corpus is not a filter, and a graph row that neither helps nor hurts
        # because it restricted nothing should say so rather than read as "the graph does not
        # work here").
        self.queries = 0
        self.queries_with_entities = 0
        self._seeds = 0
        self._reached = 0
        self._pool_fraction = 0.0

    def rows_for(self, query: str) -> set[int]:
        traversal = graph.traversal_augmented(
            self.catalog, query, self._passage_index,
            hops=self.hops, direction=self.direction,
        )
        rows = {self._row_of[pid] for pid in traversal.passage_ids}
        self.queries += 1
        self.queries_with_entities += bool(traversal.seeds)
        self._seeds += len(traversal.seeds)
        self._reached += len(traversal.reached)
        self._pool_fraction += len(rows) / len(self._row_of)
        return rows

    def stats(self) -> dict:
        per_query = self.queries or 1
        return {
            "graph_hops": self.hops,
            "graph_direction": self.direction,
            "graph_queries": self.queries,
            "graph_fired_rate": round(self.queries_with_entities / per_query, 4),
            "graph_seeds_mean": round(self._seeds / per_query, 3),
            "graph_reached_mean": round(self._reached / per_query, 3),
            "graph_pool_fraction_mean": round(self._pool_fraction / per_query, 4),
        }


class _BM25Component:
    """Okapi BM25 over `tokenize`. k1/b left at rank_bm25's defaults (1.5 / 0.75) — reported
    rather than tuned, because a lexical baseline tuned on this corpus stops being a baseline.
    """

    # A zero BM25 score means the query and the passage share no term at all. See `_top_indices`.
    floor: float | None = 0.0

    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi

        self.k1 = 1.5
        self.b = 0.75
        self._bm25 = BM25Okapi([tokenize(t) for t in texts], k1=self.k1, b=self.b)

    def scores(self, query: str):
        return self._bm25.get_scores(tokenize(query))


class _DenseComponent:
    """Off-the-shelf bi-encoder, cosine similarity over L2-normalized embeddings.

    Cosine and not dot product: the fine-tuned model in Part 5 is trained with a cosine objective,
    and scoring the base checkpoint by dot while the fine-tune is scored by cosine would put a
    similarity-function change inside the row that claims to measure fine-tuning.
    """

    # Cosine is in [-1, 1], so unlike BM25 a relevant-but-weak hit can score negative. A floor
    # would drop those; it belongs to lexical scoring only.
    floor: float | None = None

    def __init__(self, texts: list[str], *, model_name: str, cache_key: str, cache_dir: Path,
                 precheck=None):
        import numpy as np

        self.np = np
        self.model_name = model_name
        self.query_prefix = query_prefix(model_name)
        self._model = None
        cache = cache_dir / f"emb-{_slug(model_name)}-{cache_key}.npy"
        # What the truncation check measured, kept next to the vectors it cleared. Without it a
        # cache hit would leave `max_seq_length` blank in the results row, and a row that cannot
        # say which sequence limit it was scored under cannot answer the truncation question later.
        self._audit_path = cache.with_suffix(".audit.json")
        self.audit: dict = {}
        if self._audit_path.exists():
            self.audit = json.loads(self._audit_path.read_text(encoding="utf-8"))
        if cache.exists():
            # A cache file is proof the truncation check passed for this exact key: the key covers
            # the checkpoint, the corpus hash and the chunking hash, and the check runs before the
            # encode that writes the file. Re-running it here would load the model just to re-derive
            # a verdict that cannot have changed.
            self.embeddings = np.load(cache)
            if self.embeddings.shape[0] != len(texts):
                raise ValueError(f"cached embeddings {cache} have the wrong row count")
        else:
            if precheck is not None:
                precheck(self)
            self.embeddings = self._encode(texts)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.embeddings)
            if self.audit:
                self._audit_path.write_text(json.dumps(self.audit, indent=2) + "\n",
                                            encoding="utf-8")

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str]):
        model = self._load_model()
        return model.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def token_lengths(self, texts: list[str]) -> tuple[int, list[int]]:
        """(max_seq_length, per-passage tokenized length) using the checkpoint's own tokenizer."""
        model = self._load_model()
        tok = model.tokenizer
        limit = int(model.max_seq_length)
        lengths = [len(tok(text, add_special_tokens=True)["input_ids"]) for text in texts]
        return limit, lengths

    def scores(self, query: str):
        model = self._load_model()
        vector = model.encode(
            [self.query_prefix + query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        return self.embeddings @ vector


def _top_indices(scores, depth: int, *, floor: float | None = 0.0,
                 restrict: set[int] | None = None) -> list[tuple[int, float]]:
    """Deepest-`depth` rows, ties broken by row index.

    Row order is sorted passage id, so the tie-break is deterministic and identical across
    components — without it, two configs could differ only in how numpy happened to order equal
    scores, and the ablation would show movement that is not retrieval.

    `restrict` limits the rows considered — the graph layer's candidate pool. It ranks WITHIN the
    pool using the same scores the unrestricted run used, so a passage the flat run buried at rank
    800 can surface at rank 3 here. That recovery is the entire point of the graph row: a filter
    applied to the flat top-k could never produce it.

    `floor` drops non-scoring rows. A BM25 score of 0 means the query and the passage share no term
    at all, so returning those would pad the candidate list to `depth` with arbitrary passages and
    quietly inflate the fused result. Dense scores are cosines and have no such zero point, so the
    floor is passed as None there.
    """
    rows = range(len(scores)) if restrict is None else sorted(restrict)
    ranked = sorted(rows, key=lambda i: (-float(scores[i]), i))
    out = [(i, float(scores[i])) for i in ranked[:depth]]
    if floor is None:
        return out
    return [(i, s) for i, s in out if s > floor]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score each candidate as sum of 1/(k + rank_i).

    RRF consumes only ranks, never scores — which is exactly why it survives in production.
    BM25 returns an unbounded term-frequency score and a bi-encoder returns a cosine in [-1, 1],
    and there is no principled normalization between them. Weighted-sum fusion requires you to
    invent one and it silently re-tunes itself whenever either retriever changes.

    Do not use weighted-sum as the fusion baseline. Run it once as an ablation row, show it
    losing, and move on.
    """
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (k + rank)
            best_rank[pid] = min(best_rank.get(pid, rank), rank)
    order = sorted(fused, key=lambda pid: (-fused[pid], best_rank[pid], pid))
    return [(pid, fused[pid]) for pid in order]


def weighted_sum_fusion(rankings, weights):
    """The ablation row that exists to lose. See rrf() for why.

    Takes SCORED rankings — list of [(passage_id, score)] — because that is the whole problem
    with it: it cannot run on ranks, so it needs a normalization, and there is no principled one
    between an unbounded BM25 score and a cosine. Min-max per candidate list is the usual
    invention and it is the one implemented here, so that the row in the table is the honest
    version of what people actually ship.

    The failure is not that it scores badly. It is that min-max re-derives itself from whatever
    scores happen to be in *this* candidate list, so the fusion silently re-tunes whenever either
    retriever changes — and a fusion whose behaviour depends on the query's score spread is not a
    fixed configuration you can put in an ablation table and defend.
    """
    if len(rankings) != len(weights):
        raise ValueError("one weight per ranking")
    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        scores = [score for _, score in ranking]
        if not scores:
            continue
        low, high = min(scores), max(scores)
        span = (high - low) or 1.0
        for pid, score in ranking:
            fused[pid] = fused.get(pid, 0.0) + weight * (score - low) / span
    return [(pid, fused[pid]) for pid in sorted(fused, key=lambda p: (-fused[p], p))]


# --------------------------------------------------------------------------------------

def _chunking_key(chunking: dict) -> str:
    """Compare chunking configs by their effective values, not by which keys were spelled out."""
    full = {"size": 512, "overlap": 0.0, "structure_aware": False}
    full.update({k: v for k, v in chunking.items() if k in full})
    return json.dumps(full, sort_keys=True)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
