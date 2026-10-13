"""Arithmetic of the serving benchmarks: recall against exact, the quantizers, and the cost model.
The timings themselves are measurements and are not tested."""

from __future__ import annotations

import pytest

from scripts import bench_index, cost

np = pytest.importorskip("numpy")


def test_recall_vs_exact_counts_overlap_of_the_exact_top_k():
    exact = [list(range(10)), list(range(10))]
    assert bench_index.recall_vs_exact([list(range(10)), list(range(10))], exact) == 1.0
    assert bench_index.recall_vs_exact([list(range(5)) + [90] * 5, list(range(10, 20))],
                                       exact) == 0.25


def test_int8_keeps_the_order_of_a_clear_winner_and_binary_packs_one_bit_per_dim():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 384)).astype("float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    binary, int8, scale = bench_index.quantize(vectors)
    assert binary.shape == (50, 48) and int8.dtype == np.int8
    q = vectors[7]
    q8 = np.clip(np.round(q / scale), -127, 127).astype(np.int32)
    assert int((int8.astype(np.int32) @ q8).argmax()) == 7


def test_the_crossover_is_where_the_daily_instance_cost_meets_the_hosted_bill():
    rows = {r["item"]: r["value"] for r in cost.model(
        {"queries": 10, "query_tokens_mean": 0.0, "passages": 1, "corpus_tokens": 0,
         "search_p95_ms": 100.0})}
    per_query = cost.RERANK_USD_PER_1K_SEARCHES / 1000
    assert rows["crossover volume"] == round(cost.INSTANCE_USD_PER_HOUR * 24 / per_query)
    assert rows["single-stream capacity at laptop p95"] == 864_000
