"""Phase D — the transfer check: the ladder, zero-shot, on public BEIR sets.

Everything in the README is measured on one synthetic corpus. This is the only file that asks
whether any of it survives contact with text the generator did not write. The expected answer for
the fine-tuned rows is a LOSS — a bi-encoder adapted to incident runbooks should get worse at
scientific claims and financial forum posts — and that is reported exactly as measured.

What runs, per set (`data/ood/<name>/`, written by `scripts/fetch_ood.py`):

    bm25            the same `tokenize` and k1/b as the in-domain row
    dense_base      BAAI/bge-small-en-v1.5, off the shelf
    dense_ft        the promoted Part 5 checkpoint
    hybrid_rrf      RRF over bm25 + dense_base
    hybrid_rrf_ft   RRF over bm25 + dense_ft
    plus_rerank     hybrid_rrf_ft + the distilled reranker, fused (`rerank.fuse_with_retriever`)
    plus_rerank_msmarco   the same with the off-the-shelf MS MARCO cross-encoder — the control

There is no graph row. Public corpora carry no service dependency graph, so `plus_graph` would
be `plus_rerank` under another name; the final stack here IS `plus_rerank`.

Same components, same candidate depth, same RRF k, same rerank depth and fusion weight as the
in-domain ladder, imported rather than restated. Metrics are `xrecall_bench.metrics`. What is NOT
the same, and is reported rather than hidden:

  - **Truncation.** In-domain chunking guarantees no passage exceeds the encoder's limit and the
    index refuses to run otherwise. Public passages are what they are: here the encoder and the
    cross-encoder truncate at 512 tokens, and the share of passages and pairs that were cut is a
    column in the output. Re-chunking BEIR would make these numbers incomparable with every
    published BEIR number, which is the point of using BEIR.
  - **Gains.** nDCG gains are the qrels grades (fiqa and scifact are binary; nfcorpus is graded).

Usage
-----
python -m scripts.fetch_ood scifact nfcorpus fiqa
python -u -m scripts.transfer                      # all sets found under data/ood
python -u -m scripts.transfer --sets scifact --max-queries 50     # smoke run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval import rerank
from retrieval.index import (
    BASE_EMBED_MODEL,
    CANDIDATE_DEPTH,
    FT_EMBED_MODEL,
    RRF_K,
    _BM25Component,
    _top_indices,
    query_prefix,
    rrf,
)
from scripts.train_embed import load_beir_dir
from xrecall_bench import metrics

SETS = ("scifact", "nfcorpus", "fiqa")
CONFIGS = ("bm25", "dense_base", "dense_ft", "hybrid_rrf", "hybrid_rrf_ft", "plus_rerank",
           "plus_rerank_msmarco")
RECALL_K = 20
OOD_ROOT = Path("data/ood")
CACHE = Path("indexes/ood")

COLUMNS = ("set", "config", "queries", "passages", "ndcg@10", "recall@20", "mrr",
           "passages_truncated_pct", "pairs_truncated_pct", "search_p95_ms")


# ── dense ───────────────────────────────────────────────────────────────────────────────────────

def _device() -> str:
    return rerank.pick_device()


def _encode_passages(model, model_name: str, ood: dict, pids: list[str]):
    """Unit vectors for every passage, cached by checkpoint + the exact passage list."""
    import numpy as np

    key = hashlib.sha256((model_name + "\n" + "\n".join(pids)).encode()).hexdigest()[:16]
    path = CACHE / f"{ood['name']}-{model_name.replace('/', '_')}-{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = model.encode([ood["passages"][p] for p in pids], batch_size=64,
                           convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def _truncated_share(tok, texts: list[str], limit: int) -> float:
    """Share of texts longer than `limit` tokens: what the encoder silently cut."""
    over = 0
    for start in range(0, len(texts), 256):
        ids = tok(texts[start:start + 256], add_special_tokens=True, truncation=False)["input_ids"]
        over += sum(len(x) > limit for x in ids)
    return over / len(texts) if texts else 0.0


def dense_rankings(model_name: str, ood: dict, pids: list[str], qids: list[str]) -> dict:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=_device())
    vectors = _encode_passages(model, model_name, ood, pids)
    prefix = query_prefix(model_name)
    q_vectors = model.encode([prefix + ood["queries"][q] for q in qids], batch_size=64,
                             convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False)
    truncated = _truncated_share(model.tokenizer, [ood["passages"][p] for p in pids],
                                 model.max_seq_length)
    out = {}
    for qid, qv in zip(qids, q_vectors):
        out[qid] = [pids[i] for i, _ in _top_indices(vectors @ qv, CANDIDATE_DEPTH, floor=None)]
    del model
    return {"rankings": out, "passages_truncated": truncated}


def bm25_rankings(ood: dict, pids: list[str], qids: list[str]) -> dict:
    bm25 = _BM25Component([ood["passages"][p] for p in pids])
    return {"rankings": {q: [pids[i] for i, _ in _top_indices(bm25.scores(ood["queries"][q]),
                                                               CANDIDATE_DEPTH, floor=bm25.floor)]
                         for q in qids},
            "passages_truncated": 0.0}


# ── rerank ──────────────────────────────────────────────────────────────────────────────────────

def rerank_rankings(model_path: str, ood: dict, base: dict[str, list[str]]) -> dict:
    """The in-domain rerank stage, over each query's fused head, fused back with its order.

    Pairs over the cross-encoder's 512-token limit are truncated (passage side only) and
    counted. In-domain they are refused; see the module docstring for why that differs here.
    """
    import torch

    model, tok, device = rerank.load(model_path)
    model.eval()
    depth, weight = rerank.RERANK_DEPTH, rerank.RERANK_FUSION_WEIGHT
    out, seconds, pairs, cut = {}, [], 0, 0
    for qid, ranked in base.items():
        head = ranked[:depth]
        if not head:
            out[qid] = ranked
            continue
        query = ood["queries"][qid]
        texts = [ood["passages"][p] for p in head]
        lengths = tok([query] * len(texts), texts, truncation=False)["input_ids"]
        pairs += len(texts)
        cut += sum(len(x) > rerank.MAX_LENGTH for x in lengths)
        started = time.perf_counter()
        with torch.inference_mode():
            enc = tok([query] * len(texts), texts, padding=True, truncation="only_second",
                      max_length=rerank.MAX_LENGTH, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            scores = model(**enc).logits.reshape(-1).float().cpu().tolist()
        seconds.append(time.perf_counter() - started)
        order = sorted(range(len(head)), key=lambda i: -scores[i])
        reranked = [(head[i], scores[i]) for i in order]
        if weight is not None:
            reranked = rerank.fuse_with_retriever(head, reranked, weight=weight, k=RRF_K)
        out[qid] = [p for p, _ in reranked] + ranked[depth:]
    del model
    return {"rankings": out, "pairs_truncated": cut / pairs if pairs else 0.0,
            "rerank_seconds": seconds}


# ── scoring ─────────────────────────────────────────────────────────────────────────────────────

def score(rankings: dict[str, list[str]], ood: dict) -> dict:
    rows = []
    for qid, retrieved in rankings.items():
        gains = ood["qrels"][qid]
        gold = set(gains)
        rows.append({"ndcg@10": metrics.ndcg_at_k(retrieved, gains, 10),
                     "recall@20": metrics.recall_at_k(retrieved, gold, RECALL_K),
                     "mrr": metrics.mrr(retrieved, gold)})
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]}


def _p95_ms(seconds: list[float]) -> float | None:
    if not seconds:
        return None
    ordered = sorted(seconds)
    return round(1000 * ordered[max(0, -(-95 * len(ordered) // 100) - 1)], 2)


def run_set(name: str, max_queries: int | None) -> list[dict]:
    ood = load_beir_dir(OOD_ROOT / name)
    if ood is None:
        print(f"{name}: NOT FOUND under {OOD_ROOT} — run `python -m scripts.fetch_ood {name}`",
              file=sys.stderr)
        return []
    pids = sorted(ood["passages"])
    qids = sorted(ood["queries"])[:max_queries] if max_queries else sorted(ood["queries"])
    print(f"\n── {name}: {len(pids)} passages, {len(qids)} judged queries ──", flush=True)

    found: dict[str, dict] = {}
    found["bm25"] = bm25_rankings(ood, pids, qids)
    found["dense_base"] = dense_rankings(BASE_EMBED_MODEL, ood, pids, qids)
    found["dense_ft"] = dense_rankings(FT_EMBED_MODEL, ood, pids, qids)
    for name_, dense in (("hybrid_rrf", "dense_base"), ("hybrid_rrf_ft", "dense_ft")):
        found[name_] = {
            "rankings": {q: [p for p, _ in rrf([found["bm25"]["rankings"][q],
                                                 found[dense]["rankings"][q]], k=RRF_K)]
                         for q in qids},
            "passages_truncated": found[dense]["passages_truncated"]}
    base = found["hybrid_rrf_ft"]["rankings"]
    for name_, model in (("plus_rerank", rerank.FT_RERANK_MODEL),
                         ("plus_rerank_msmarco", rerank.MSMARCO_CROSS_ENCODER)):
        found[name_] = {**rerank_rankings(model, ood, base),
                        "passages_truncated": found["hybrid_rrf_ft"]["passages_truncated"]}

    rows = []
    for config in CONFIGS:
        got = found[config]
        row = {"set": name, "config": config, "queries": len(qids), "passages": len(pids),
               **score(got["rankings"], ood),
               "passages_truncated_pct": round(100 * got["passages_truncated"], 2),
               "pairs_truncated_pct": (round(100 * got["pairs_truncated"], 2)
                                       if "pairs_truncated" in got else ""),
               "search_p95_ms": _p95_ms(got.get("rerank_seconds", [])) or ""}
        rows.append(row)
        print(f"  {config:<20} nDCG@10 {row['ndcg@10']:.4f}  recall@20 {row['recall@20']:.4f}  "
              f"trunc {row['passages_truncated_pct']}%", flush=True)
    return rows


def write_report(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "transfer.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    sets = list(dict.fromkeys(r["set"] for r in rows))
    by = {(r["set"], r["config"]): r for r in rows}
    lines = ["# Transfer check — the ladder, zero-shot, on public BEIR sets", "",
             ("`python -u -m scripts.transfer`. Test qrels, judged queries only. No graph row: "
              "public corpora have no service graph, so the final stack is `plus_rerank`."), "",
             "nDCG@10 (recall@20)", "",
             "| config | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for config in CONFIGS:
        lines.append(f"| `{config}` | " + " | ".join(
            f"{by[(s, config)]['ndcg@10']:.4f} ({by[(s, config)]['recall@20']:.4f})"
            for s in sets) + " |")
    lines += ["", "Fine-tune and final stack against the off-the-shelf rows:", ""]
    for s in sets:
        def g(c, s=s):
            return by[(s, c)]["ndcg@10"]
        lines.append(f"- **{s}**: dense_ft − dense_base {g('dense_ft') - g('dense_base'):+.4f}; "
                     f"plus_rerank − hybrid_rrf {g('plus_rerank') - g('hybrid_rrf'):+.4f}; "
                     f"distilled − MS MARCO {g('plus_rerank') - g('plus_rerank_msmarco'):+.4f}; "
                     f"best row `{max(CONFIGS, key=g)}` ({max(g(c) for c in CONFIGS):.4f}).")
    lines += ["", ("Truncated at 512 tokens (silently, by the encoder; passage side, by the "
                   "cross-encoder):"), ""]
    for s in sets:
        lines.append(f"- **{s}**: {by[(s, 'dense_base')]['passages_truncated_pct']}% of "
                     f"passages, {by[(s, 'plus_rerank')]['pairs_truncated_pct']}% of rerank pairs")
    (out_dir / "transfer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("What runs")[0])
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--max-queries", type=int, help="smoke runs only; the report says so")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    rows = []
    for name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        rows += run_set(name, args.max_queries)
    if not rows:
        return 1
    out = Path(args.results) if not args.max_queries else CACHE / "smoke"
    write_report(rows, out)
    print(f"\nwritten    {out / 'transfer.csv'}, {out / 'transfer.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
