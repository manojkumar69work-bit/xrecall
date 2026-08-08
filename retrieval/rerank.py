"""Cross-encoder reranking: top-50 from the bi-encoder down to top-10.

The bi-encoder embeds query and passage independently, so passage vectors are precomputed and
search is a dot product. The cross-encoder reads the pair jointly, which is why it is more
accurate and why it costs a forward pass per candidate — 50 candidates is 50 forward passes per
query, and it will dominate p95. That trade is the whole reason the two-stage split exists.
"""

# Report the sweep, not just the chosen value: rerank depth {0, 10, 25, 50} x nDCG@10 x p95.
# This is the table that shows a system was understood rather than a model trained. There is
# usually a knee around 25 — find yours and say where it was.
RERANK_DEPTHS = (0, 10, 25, 50)


class CrossEncoderReranker:
    """Distilled from the teacher's listwise judgments (scripts/train_reranker.py).

    4-6 layer MiniLM-class model. Small on purpose: this runs per candidate.
    """

    def __init__(self, model_path: str):
        raise NotImplementedError

    def rerank(self, query: str, candidates: list[str], depth: int = 50) -> list[str]:
        raise NotImplementedError
