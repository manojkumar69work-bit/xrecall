"""Cross-encoder reranking: the bi-encoder's top-25, reordered and fused back with its own order.

The spec says top-50; the dev sweep moved the depth to 25 (see RERANK_DEPTH).

The bi-encoder embeds query and passage independently, so passage vectors are precomputed and
search is a dot product. The cross-encoder reads the pair jointly, which is why it is more
accurate and why it costs a forward pass per candidate — 50 candidates is 50 forward passes per
query, and it will dominate p95. That trade is the whole reason the two-stage split exists.
"""

from __future__ import annotations

import time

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


# Depth the `plus_rerank` row reranks to. The spec says top-50; the dev sweep
# (results/rerank_sweep.csv, fused at RERANK_FUSION_WEIGHT) put the knee at 25: macro nDCG@10
# 0.6217 at a 99ms rerank p95, against 0.6211 at 205ms for 50. Frozen here for the ablation ladder.
RERANK_DEPTH = 25

# The reranker's order is FUSED with the retriever's, not substituted for it. The first distilled
# run replaced the head outright and landed 0.121 macro nDCG@10 below `hybrid_rrf_ft` on dev
# (results/rerank_training.md): it wins policy/temporal/procedure and collapses multi-hop and
# causal, where the retriever's order was already right and a query-blind-ish student (0.84)
# scrambles it. Weighted RRF over the two head rankings keeps the retriever's vote:
#
#     score(p) = 1 / (k + retriever_rank) + w / (k + reranker_rank)
#
# Ranks, never logits, for the reason `index.rrf` gives. w = 0.5 is the dev pick from a 3 depths x
# 4 weights probe (0.25 / 0.5 / 1 / 2): 0.6211 at depth 50 against 0.6043 for the retriever alone,
# and every weight >= 1 gave back most of the gain on multi-hop. Picked on dev ONCE and frozen;
# None restores the pure reorder the first run measured.
RERANK_FUSION_WEIGHT: float | None = 0.5

# The cross-encoder reads query and passage as ONE sequence, so its limit is on the pair. MiniLM's
# position table is 512. The Part 2 chunking froze passages at 256 bge tokens, which leaves room for
# any question in the set — and `check_lengths` is what makes that a fact rather than a hope.
# Truncation here is pitfall 4 again, on the other model: the tail of the passage is dropped with
# no error, and a fact at the end of a runbook stops counting toward the score.
MAX_LENGTH = 512

# Pairs per forward pass at inference. Throughput only; scoring is per pair, so batching cannot
# change a score.
SCORE_BATCH = 64


def fuse_with_retriever(head: list[str], reranked: list[tuple[str, float]], *, weight: float,
                        k: int) -> list[tuple[str, float]]:
    """Weighted RRF of the retriever's head order and the reranker's order of the same passages.

    `head` is the retriever's order, best first; `reranked` is what `CrossEncoderReranker.rerank`
    returned for it. Ties go to the better retriever rank, so weight 0 reproduces `head` exactly.
    """
    if sorted(head) != sorted(pid for pid, _ in reranked):
        raise ValueError("the reranker must return exactly the passages it was handed")
    by_reranker = {pid: rank for rank, (pid, _) in enumerate(reranked, start=1)}
    by_retriever = {pid: rank for rank, pid in enumerate(head, start=1)}
    fused = {pid: 1.0 / (k + by_retriever[pid]) + weight / (k + by_reranker[pid]) for pid in head}
    order = sorted(head, key=lambda pid: (-fused[pid], by_retriever[pid]))
    return [(pid, fused[pid]) for pid in order]


def pick_device(requested: str | None = None) -> str:
    """mps, then cuda, then cpu — the same order the bi-encoder trainer uses."""
    import torch

    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def check_lengths(tok, query: str, texts: list[str], max_length: int = MAX_LENGTH) -> int:
    """Raise if any (query, passage) pair would be truncated; return the longest pair's length.

    Tokenized with `truncation=False` on purpose: a tokenizer allowed to truncate reports the
    truncated length, which is always within the limit, and the check would pass by construction.
    """
    if not texts:
        return 0
    lengths = [len(ids) for ids in tok([query] * len(texts), texts, add_special_tokens=True,
                                       truncation=False)["input_ids"]]
    longest = max(lengths)
    if longest > max_length:
        from retrieval.index import TruncationError

        over = sum(n > max_length for n in lengths)
        raise TruncationError(
            f"{over} of {len(texts)} (query, passage) pairs exceed the cross-encoder's "
            f"max_length={max_length} (longest {longest} tokens) for query {query[:80]!r}. Every "
            "one would lose its tail silently. Shorten the chunks or raise MAX_LENGTH only if the "
            "checkpoint's position table allows it — do not proceed and report the numbers."
        )
    return longest


def score_pairs(model, tok, queries: list[str], texts: list[str], *, device: str,
                batch_size: int = SCORE_BATCH):
    """Raw relevance logits for each (query, passage) pair, as a 1-D tensor on `device`.

    The ONE forward pass. The trainer calls it with gradients on and the reranker calls it under
    `inference_mode`, so a train/serve difference in tokenization, padding or which logit is read
    has nowhere to live. Raw logits rather than a sigmoid: the order is what is used, and a
    monotone squash on top would only cost precision near the ties.
    """
    import torch

    out = []
    for start in range(0, len(texts), batch_size):
        enc = tok(queries[start:start + batch_size], texts[start:start + batch_size],
                  padding=True, truncation=False, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out.append(model(**enc).logits.reshape(-1).float())
    return torch.cat(out) if out else torch.zeros(0, device=device)


def load(model_path: str, *, device: str | None = None):
    """(model, tokenizer, device) for a single-logit sequence-classification checkpoint.

    A checkpoint with more than one label is refused rather than read at logit 0: an NLI or
    sentiment head loaded here would produce a ranking, and it would look like a weak reranker.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    if model.config.num_labels != 1:
        raise ValueError(f"{model_path} has {model.config.num_labels} labels; a reranker scores "
                         "each pair with exactly one logit")
    device = pick_device(device)
    return model.to(device), tok, device


class CrossEncoderReranker:
    """Distilled from the teacher's listwise judgments (scripts/train_reranker.py).

    4-6 layer MiniLM-class model. Small on purpose: this runs per candidate.

    Reorders the first `depth` candidates and leaves every candidate below them exactly where the
    retriever put it. That is what makes the depth-0 row of the sweep byte-identical to the row
    below it in the ladder, and what makes recall past `depth` the retriever's number and not the
    reranker's.

    Timings are kept per call so the sweep can report p95 rather than a mean: the cost of a
    cross-encoder is a tail-latency cost, and the mean hides exactly the queries it lands on.
    """

    def __init__(self, model_path: str, *, device: str | None = None,
                 max_length: int = MAX_LENGTH, batch_size: int = SCORE_BATCH):
        self.model_path = model_path
        self.max_length = max_length
        self.batch_size = batch_size
        self.model, self.tok, self.device = load(model_path, device=device)
        self.model.eval()
        self.seconds: list[float] = []
        self.longest_pair = 0
        # One throwaway pass, so the first query's latency is not the accelerator compiling its
        # kernels. Without it the p95 of a short sweep is partly a measurement of start-up.
        self.score("warm up", ["warm up"])
        self.seconds.clear()
        self.longest_pair = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        import torch

        self.longest_pair = max(self.longest_pair,
                                check_lengths(self.tok, query, texts, self.max_length))
        with torch.inference_mode():
            logits = score_pairs(self.model, self.tok, [query] * len(texts), texts,
                                 device=self.device, batch_size=self.batch_size)
        return logits.cpu().tolist()

    def rerank(self, query: str, ranked: list[tuple[str, str]],
               depth: int = RERANK_DEPTH) -> list[tuple[str, float]]:
        """`ranked` is (passage id, text), best first. Returns (passage id, score) for the head.

        Only the reranked head is returned, with cross-encoder scores; the caller appends its own
        tail. Ties keep the retriever's order — `sorted` is stable and the key is the score alone —
        so two identical passages cannot swap places on float noise.
        """
        head = ranked[:max(0, depth)]
        if depth <= NO_RERANK or not head:
            return []
        started = time.perf_counter()
        scores = self.score(query, [text for _, text in head])
        self.seconds.append(time.perf_counter() - started)
        order = sorted(range(len(head)), key=lambda i: -scores[i])
        return [(head[i][0], scores[i]) for i in order]

    def describe(self) -> dict:
        return {"rerank_model": self.model_path, "rerank_device": self.device,
                "rerank_max_length": self.max_length, "rerank_longest_pair": self.longest_pair}
