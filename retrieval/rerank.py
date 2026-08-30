"""Cross-encoder reranking: top-50 from the bi-encoder down to top-10.

The bi-encoder embeds query and passage independently, so passage vectors are precomputed and
search is a dot product. The cross-encoder reads the pair jointly, which is why it is more
accurate and why it costs a forward pass per candidate — 50 candidates is 50 forward passes per
query, and it will dominate p95. That trade is the whole reason the two-stage split exists.
"""

# ── checkpoints, spelled once ───────────────────────────────────────────────────────────────────
# Here rather than in the trainer, for the same reason BASE_EMBED_MODEL lives in index.py: the
# trainer, the ablation row and the control row must all name the same files, and two places to
# spell a checkpoint is one place for a control row to drift away from its treatment row.
#
# BASE is a bare backbone with no ranking supervision of its own. The obvious alternative,
# `cross-encoder/ms-marco-MiniLM-L-6-v2`, is already a trained reranker — starting there would
# make the `plus_rerank` row measure the teacher's judgments PLUS MS MARCO's half-million human
# labels, while the table called it distillation. That is pitfall 15 wearing a different hat
# (the bi-encoder rows share a base checkpoint for exactly this reason).
#
# So the ms-marco model stays in the project as a CONTROL, scored zero-shot: it answers "was
# collecting judgments worth it, or would an off-the-shelf reranker have done the same job?" —
# which is the first question anyone reading the ablation will ask, and a fair result either way.
BASE_CROSS_ENCODER = "nreimers/MiniLM-L6-H384-uncased"
MSMARCO_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FT_RERANK_MODEL = "checkpoints/reranker"   # where scripts/train_reranker.py promotes the winner

# Report the sweep, not just the chosen value: rerank depth {0, 10, 25, 50} x nDCG@10 x p95.
# This is the table that shows a system was understood rather than a model trained. There is
# usually a knee around 25 — find yours and say where it was.
RERANK_DEPTHS = (0, 10, 25, 50)

# Depth 0 means "do not rerank", and the sweep's depth-0 row must come out byte-identical to the
# row below it in the ablation ladder. It is the cheapest available check that the rerank stage
# is a pure reordering of the top d and not quietly touching the tail, the fusion or the scores.
NO_RERANK = 0


class CrossEncoderReranker:
    """Distilled from the teacher's listwise judgments (scripts/train_reranker.py).

    4-6 layer MiniLM-class model. Small on purpose: this runs per candidate.
    """

    def __init__(self, model_path: str):
        raise NotImplementedError

    def rerank(self, query: str, candidates: list[str], depth: int = 50) -> list[str]:
        raise NotImplementedError
