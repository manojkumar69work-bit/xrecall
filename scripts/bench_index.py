"""Part 9 — ANN index sweep and the compression funnel.

INDEX SWEEP: exact (flat) vs HNSW at {M=16,32} x {efConstruction=200,400} x {efSearch=32,64,128}.
Report recall-vs-exact, p95, index build time, and memory. The point is that ANN recall is a
TUNABLE LOSS, not a free speedup — most people quote HNSW latency having never measured what it
dropped.

Do not omit efConstruction. It governs how thoroughly the graph is built and is paid once at
index time rather than per query. A graph built at efConstruction=40 has a recall ceiling NO
efSearch value can recover: sweep efSearch to 512, watch latency triple, see recall plateau
below exact, and conclude ANN is worse than it is. The failure looks identical to a bad model
(pitfall 14). Report build time alongside, since that is what high efConstruction actually costs.

COMPRESSION FUNNEL — staged, not a swap. What the funnel protects is the cross-encoder, which is
a real forward pass per candidate. Stages 2 and 3 rescore against vectors already resident in
memory — no model forward pass — which is why the funnel is cheap and the naive version is not.

    stage 1  binary        Hamming       corpus -> 250
    stage 2  int8          dot product      250 -> 100
    stage 3  fp32          cosine           100 -> 50
    stage 4  cross-encoder    -              50 -> 10

Report recall AND cumulative latency at EVERY stage, not just at the end. The per-stage table is
the entire value of this section: it shows which stage is actually losing recall.

Widths above are already scaled down from the web-scale sizing in the spec, on purpose. At
6,604 passages flat exact search runs in well under a millisecond and none of this is
load-bearing — the README says so plainly. Claiming to have optimized a bottleneck that does not
exist at this scale is the fastest way to lose a reviewer's trust for every other number in the
file.

WHAT IS MEASURED, AND ON WHAT
-----------------------------
Vectors are the promoted fine-tuned checkpoint's (`dense_ft`), loaded from the same cache the
ablation scored, so nothing here re-encodes the corpus. Recall-vs-exact and latency use every
question in all three cohorts (1,125 queries) — nothing is tuned here, so there is no selection to
protect test from, and more queries make a steadier p95. nDCG@10 against gold is on the test
cohort, through `xrecall_bench.metrics`, so the funnel's end-to-end cost is in the same unit as
the ablation. Every search is single-query and single-threaded (hnswlib `num_threads=1`), timed
around the search call only — the query encode is the same for every row and is reported once.

The stage-4 cross-encoder is the distilled reranker, fused with the fp32 order exactly as the
`plus_rerank` row does it (`rerank.fuse_with_retriever`). Its depth is the funnel's 50, not the
ladder's 25, because the funnel's widths are the spec's.

Writes results/index_sweep.csv, results/funnel.csv and results/bench.md. Cost and crossover are
not computed here: they need hosted-API prices, which are not a measurement this repo can make.

Usage
-----
python -u -m scripts.bench_index
python -u -m scripts.bench_index --max-queries 100     # smoke run; writes under indexes/
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval import rerank
from retrieval.index import RRF_K, Index, config_for
from xrecall_bench import metrics, questions
from xrecall_bench.corpus import Corpus

M_VALUES = (16, 32)
EF_CONSTRUCTION = (200, 400)
EF_SEARCH = (32, 64, 128)
RECALL_AT = 10
FUNNEL = (("binary", 250), ("int8", 100), ("fp32", 50), ("cross-encoder", 10))
SEED = 1

SWEEP_COLUMNS = ("index", "M", "ef_construction", "ef_search", f"recall@{RECALL_AT}_vs_exact",
                 "test_ndcg@10", "search_p50_ms", "search_p95_ms", "build_s", "index_mb")
FUNNEL_COLUMNS = ("stage", "keep", f"recall@{RECALL_AT}_of_exact_kept", "test_ndcg@10",
                  "stage_p95_ms", "cumulative_p95_ms", "vectors_mb")


def p_ms(seconds: list[float], q: int) -> float:
    """Nearest-rank percentile in milliseconds."""
    ordered = sorted(seconds)
    return round(1000 * ordered[max(0, -(-q * len(ordered) // 100) - 1)], 4)


def load(max_queries: int | None):
    """(passage ids, fp32 unit vectors, query texts, query vectors, test questions, corpus)."""
    corpus = Corpus("data/corpus")
    index = Index(corpus, config_for("dense_ft", corpus.chunking))
    dense = index._dense
    splits = questions.split_by_entity_cohort(questions.generate(corpus, seed=SEED), seed=SEED)
    every = [q for split in ("train", "dev", "test") for q in splits[split]]
    if max_queries:
        every = every[:max_queries]
    model = dense._load_model()
    started = time.perf_counter()
    q_vectors = model.encode([dense.query_prefix + q.text for q in every], batch_size=64,
                             convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False)
    encode_ms = 1000 * (time.perf_counter() - started) / len(every)
    return {"pids": index.passage_ids, "vectors": dense.embeddings.astype("float32"),
            "questions": every, "q_vectors": q_vectors.astype("float32"),
            "test": [q for q in splits["test"] if q in every], "corpus": corpus,
            "encode_ms_per_query": round(encode_ms, 2)}


def exact_top(vectors, q_vectors, k: int):
    import numpy as np

    out, seconds = [], []
    for qv in q_vectors:
        started = time.perf_counter()
        scores = vectors @ qv
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        seconds.append(time.perf_counter() - started)
        out.append(top.tolist())
    return out, seconds


def test_ndcg(data, rankings: list[list[int]]) -> float:
    """Macro nDCG@10 over families on the test questions with a gold set — the ablation's macro,
    so the exact row here reproduces `dense_ft`'s test number. A mean over questions instead
    would weight families by how many questions the generator happened to make."""
    position = {q.question_id: i for i, q in enumerate(data["questions"])}
    corpus, pids, by_family = data["corpus"], data["pids"], {}
    for q in data["test"]:
        gold = corpus.relevant_passages(q)
        if not gold:
            continue
        retrieved = [pids[i] for i in rankings[position[q.question_id]]]
        by_family.setdefault(q.family, []).append(
            metrics.ndcg_at_k(retrieved, {p: corpus.fact_coverage(p, q) for p in gold}, 10))
    if not by_family:
        return 0.0
    return round(sum(sum(v) / len(v) for v in by_family.values()) / len(by_family), 4)


def recall_vs_exact(found: list[list[int]], exact: list[list[int]], k: int = RECALL_AT) -> float:
    hits = [len(set(f) & set(e[:k])) / k for f, e in zip(found, exact)]
    return round(sum(hits) / len(hits), 4)


# ── the HNSW sweep ──────────────────────────────────────────────────────────────────────────────

def sweep(data) -> list[dict]:
    import hnswlib

    vectors, q_vectors = data["vectors"], data["q_vectors"]
    exact, exact_s = exact_top(vectors, q_vectors, RECALL_AT)
    rows = [{"index": "exact (flat)", "M": "", "ef_construction": "", "ef_search": "",
             f"recall@{RECALL_AT}_vs_exact": 1.0, "test_ndcg@10": test_ndcg(data, exact),
             "search_p50_ms": p_ms(exact_s, 50), "search_p95_ms": p_ms(exact_s, 95),
             "build_s": 0.0, "index_mb": round(vectors.nbytes / 2**20, 2)}]
    print(f"  exact: p95 {rows[0]['search_p95_ms']}ms", flush=True)
    for m in M_VALUES:
        for ef_c in EF_CONSTRUCTION:
            index = hnswlib.Index(space="ip", dim=vectors.shape[1])
            started = time.perf_counter()
            index.init_index(max_elements=len(vectors), M=m, ef_construction=ef_c,
                             random_seed=SEED)
            index.add_items(vectors, list(range(len(vectors))), num_threads=1)
            build_s = time.perf_counter() - started
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "hnsw.bin")
                index.save_index(path)
                size_mb = os.path.getsize(path) / 2**20
            index.set_num_threads(1)
            for ef_s in EF_SEARCH:
                index.set_ef(ef_s)
                found, seconds = [], []
                for qv in q_vectors:
                    started = time.perf_counter()
                    labels, _ = index.knn_query(qv, k=RECALL_AT)
                    seconds.append(time.perf_counter() - started)
                    found.append(labels[0].tolist())
                row = {"index": "hnsw", "M": m, "ef_construction": ef_c, "ef_search": ef_s,
                       f"recall@{RECALL_AT}_vs_exact": recall_vs_exact(found, exact),
                       "test_ndcg@10": test_ndcg(data, found),
                       "search_p50_ms": p_ms(seconds, 50), "search_p95_ms": p_ms(seconds, 95),
                       "build_s": round(build_s, 3), "index_mb": round(size_mb, 2)}
                rows.append(row)
                print(f"  M={m} efC={ef_c} efS={ef_s}: recall {row[f'recall@{RECALL_AT}_vs_exact']}"
                      f"  p95 {row['search_p95_ms']}ms  build {row['build_s']}s", flush=True)
    return rows


# ── the compression funnel ──────────────────────────────────────────────────────────────────────

def quantize(vectors):
    """Binary sign codes (packed bits) and symmetric per-dimension int8."""
    import numpy as np

    binary = np.packbits(vectors > 0, axis=1)
    scale = np.abs(vectors).max(axis=0) / 127.0
    scale[scale == 0] = 1.0
    int8 = np.clip(np.round(vectors / scale), -127, 127).astype(np.int8)
    return binary, int8, scale


def funnel(data) -> list[dict]:
    import numpy as np

    vectors, q_vectors, pids, corpus = (data["vectors"], data["q_vectors"], data["pids"],
                                        data["corpus"])
    binary, int8, scale = quantize(vectors)
    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    exact, _ = exact_top(vectors, q_vectors, RECALL_AT)
    reranker = rerank.CrossEncoderReranker(rerank.FT_RERANK_MODEL)
    texts = [q.text for q in data["questions"]]

    kept = {name: [] for name, _ in FUNNEL}
    seconds = {name: [] for name, _ in FUNNEL}
    for qi, qv in enumerate(q_vectors):
        # 1: Hamming over packed sign bits, whole corpus.
        started = time.perf_counter()
        qbits = np.packbits(qv > 0)
        distance = popcount[np.bitwise_xor(binary, qbits)].sum(axis=1)
        stage = np.argsort(distance, kind="stable")[:FUNNEL[0][1]]
        seconds["binary"].append(time.perf_counter() - started)
        kept["binary"].append(stage.tolist())
        # 2: int8 dot product over the survivors (query quantized with the corpus scale).
        started = time.perf_counter()
        q8 = np.clip(np.round(qv / scale), -127, 127).astype(np.int32)
        dots = int8[stage].astype(np.int32) @ q8
        stage = stage[np.argsort(-dots, kind="stable")[:FUNNEL[1][1]]]
        seconds["int8"].append(time.perf_counter() - started)
        kept["int8"].append(stage.tolist())
        # 3: fp32 cosine over the survivors.
        started = time.perf_counter()
        cos = vectors[stage] @ qv
        stage = stage[np.argsort(-cos, kind="stable")[:FUNNEL[2][1]]]
        seconds["fp32"].append(time.perf_counter() - started)
        kept["fp32"].append(stage.tolist())
        # 4: the cross-encoder, fused with the fp32 order as plus_rerank does.
        head = [pids[i] for i in stage]
        started = time.perf_counter()
        scored = reranker.rerank(texts[qi], [(p, corpus.passages[p].text) for p in head],
                                 len(head))
        fused = rerank.fuse_with_retriever(head, scored, weight=rerank.RERANK_FUSION_WEIGHT,
                                           k=RRF_K)
        seconds["cross-encoder"].append(time.perf_counter() - started)
        row_of = {p: i for i, p in enumerate(pids)}
        kept["cross-encoder"].append([row_of[p] for p, _ in fused[:FUNNEL[3][1]]])
        if (qi + 1) % 200 == 0:
            print(f"  funnel {qi + 1}/{len(q_vectors)}", flush=True)

    sizes = {"binary": binary.nbytes, "int8": int8.nbytes + scale.nbytes, "fp32": vectors.nbytes,
             "cross-encoder": 0}
    rows, cumulative = [], [0.0] * len(q_vectors)
    for name, keep in FUNNEL:
        cumulative = [c + s for c, s in zip(cumulative, seconds[name])]
        found = kept[name]
        rows.append({"stage": name, "keep": keep,
                     f"recall@{RECALL_AT}_of_exact_kept": recall_vs_exact(found, exact),
                     "test_ndcg@10": test_ndcg(data, found),
                     "stage_p95_ms": p_ms(seconds[name], 95),
                     "cumulative_p95_ms": p_ms(cumulative, 95),
                     "vectors_mb": round(sizes[name] / 2**20, 3) if sizes[name] else ""})
    return rows


# ── report ──────────────────────────────────────────────────────────────────────────────────────

def write(out: Path, sweep_rows: list[dict], funnel_rows: list[dict], data) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, columns, rows in (("index_sweep.csv", SWEEP_COLUMNS, sweep_rows),
                                ("funnel.csv", FUNNEL_COLUMNS, funnel_rows)):
        with (out / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    r = f"recall@{RECALL_AT}_vs_exact"
    lines = ["# Index sweep and compression funnel (Part 9)", "",
             (f"`dense_ft` vectors, {len(data['pids'])} passages x {data['vectors'].shape[1]} "
              f"dims; {len(data['questions'])} queries for recall and latency, test cohort for "
              "nDCG@10. Single-query, single-threaded, search call only; query encode "
              f"{data['encode_ms_per_query']} ms/query on top of every row."), "",
             "## HNSW vs exact", "",
             ("| index | M | efC | efS | recall@10 vs exact | test nDCG@10 | p50 ms | p95 ms | "
              "build s | MB |"), "|---|---|---|---|---|---|---|---|---|---|"]
    for x in sweep_rows:
        lines.append(f"| {x['index']} | {x['M']} | {x['ef_construction']} | {x['ef_search']} | "
                     f"{x[r]} | {x['test_ndcg@10']} | {x['search_p50_ms']} | "
                     f"{x['search_p95_ms']} | {x['build_s']} | {x['index_mb']} |")
    rk = f"recall@{RECALL_AT}_of_exact_kept"
    lines += ["", "## Compression funnel", "",
              ("| stage | keep | exact top-10 still kept | test nDCG@10 | stage p95 ms | "
               "cumulative p95 ms | vectors MB |"), "|---|---|---|---|---|---|---|"]
    for x in funnel_rows:
        lines.append(f"| {x['stage']} | {x['keep']} | {x[rk]} | {x['test_ndcg@10']} | "
                     f"{x['stage_p95_ms']} | {x['cumulative_p95_ms']} | {x['vectors_mb']} |")
    (out / "bench.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("WHAT IS MEASURED")[0])
    ap.add_argument("--max-queries", type=int, help="smoke runs only")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    data = load(args.max_queries)
    print(f"{len(data['pids'])} passages, {len(data['questions'])} queries, "
          f"{len(data['test'])} test questions", flush=True)
    print("── HNSW sweep ──", flush=True)
    sweep_rows = sweep(data)
    print("── funnel ──", flush=True)
    funnel_rows = funnel(data)
    for x in funnel_rows:
        print(f"  {x['stage']:<14} keep {x['keep']:>3}  "
              f"exact-top-10 kept {x[f'recall@{RECALL_AT}_of_exact_kept']}  "
              f"nDCG {x['test_ndcg@10']}  cumulative p95 {x['cumulative_p95_ms']}ms", flush=True)
    out = Path(args.results) if not args.max_queries else Path("indexes/bench-smoke")
    write(out, sweep_rows, funnel_rows, data)
    print(f"written    {out / 'index_sweep.csv'}, {out / 'funnel.csv'}, {out / 'bench.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
