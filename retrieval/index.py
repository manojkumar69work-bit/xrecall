"""ONE indexing and search interface for every configuration: BM25, dense, graph, fused.

This file carries the project's integrity. If BM25 and dense are scored through different code
paths — different chunk handling, different normalization, different top-k truncation — then
the ablation table in Part 7 compares harnesses, not retrievers, and every row of it is
uninterpretable. Every config below is the same class with different components enabled.
"""

from dataclasses import dataclass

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

# RRF is not parameter-free, and saying so is the point. k=60 is conventional: small k weights
# the first few positions heavily (precision), large k flattens toward a union of the candidate
# lists (recall). Tune on dev ONCE, freeze, and report the value — "60, because it's the
# default" is an acceptable answer only if you know what it traded away.
RRF_K = 60


@dataclass
class IndexConfig:
    chunking: dict           # the frozen winner of the Part 2 sweep
    embed_model: str | None
    use_bm25: bool = True
    use_dense: bool = True
    use_graph: bool = False
    rrf_k: int = RRF_K


class Index:
    """Build once, search many. Exposes `search(query, k)` so leaderboard.py can score it."""

    def __init__(self, corpus, config: IndexConfig):
        self.corpus = corpus
        self.config = config
        self._assert_no_truncation()
        raise NotImplementedError

    def _assert_no_truncation(self) -> None:
        """No tokenized chunk may exceed the embedding model's max_seq_length.

        Pitfall 4, and it is silent: small sentence-transformer models routinely cap at 256 or
        512 tokens. If the chunking sweep settled on 1024, the model drops the tail of every
        passage — no error, no warning — and facts at the end of a runbook become unretrievable
        while the loss curve looks perfect.

        Re-assert on any base-model change; the limit moves.
        """
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[str]:
        """Retrieve through whichever components this config enables, fused by RRF."""
        raise NotImplementedError


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: score each candidate as sum of 1/(k + rank_i).

    RRF consumes only ranks, never scores — which is exactly why it survives in production.
    BM25 returns an unbounded term-frequency score and a bi-encoder returns a cosine in [-1, 1],
    and there is no principled normalization between them. Weighted-sum fusion requires you to
    invent one and it silently re-tunes itself whenever either retriever changes.

    Do not use weighted-sum as the fusion baseline. Run it once as an ablation row, show it
    losing, and move on.
    """
    raise NotImplementedError


def weighted_sum_fusion(rankings, weights):
    """The ablation row that exists to lose. See rrf() for why."""
    raise NotImplementedError
