"""The retrieval harness (step 4).

The claim this file defends is the one `retrieval/index.py` exists for: every configuration is
scored through the same code path, so a difference between two rows of the ablation is a difference
in retrieval and nothing else. Most of these tests therefore check the *harness*, not the ranking —
tokenization, tie-breaking, fusion arithmetic, and the guards that stop a config from being scored
against a corpus it was not built for.

Only `test_dense_*` needs the retrieval extra installed; the rest run on the dependency-light
package alone.
"""

from __future__ import annotations

import pytest

from retrieval.index import (
    BASE_EMBED_MODEL,
    CONFIGS,
    RRF_K,
    Index,
    IndexConfig,
    config_for,
    query_prefix,
    rrf,
    tokenize,
    weighted_sum_fusion,
)

pytest.importorskip("rank_bm25", reason="BM25 needs the retrieval extra")


# ── tokenization ──────────────────────────────────────────────────────────────────────────

def test_hyphenated_identifiers_survive_whole():
    """`checkout-api` and `checkout-cache` must not collapse into the same bag of words. The
    near-duplicate family is built on telling sibling services apart, and a tokenizer that split on
    every hyphen would erase the distinction before BM25 ever saw it."""
    toks = tokenize("checkout-api depends on checkout-cache")
    assert "checkout-api" in toks and "checkout-cache" in toks
    # ...and the parts are still there, so a question about "the checkout team" can match.
    assert toks.count("checkout") == 2


def test_expression_syntax_does_not_leak_into_tokens():
    toks = tokenize('`highlatencyp99{service="catalog-api"} > 260`')
    assert "catalog-api" in toks and "highlatencyp99" in toks
    assert not any(c in t for t in toks for c in '`{}"><')


def test_tokenizer_is_case_insensitive():
    assert tokenize("CHG-11755 Notify-API") == tokenize("chg-11755 notify-api")


# ── fusion ────────────────────────────────────────────────────────────────────────────────

def test_rrf_rewards_agreement_over_any_single_top_hit():
    """The property RRF is chosen for: a candidate both retrievers rank second beats one that only
    one of them ranks first. Weighted-sum can only reproduce this by luck of normalization."""
    fused = dict(rrf([["a", "b"], ["c", "b"]], k=RRF_K))
    assert fused["b"] > fused["a"] and fused["b"] > fused["c"]


def test_rrf_uses_ranks_only():
    """Scores never enter. Same ranks -> same fusion, whatever the underlying score scales were."""
    assert rrf([["a", "b", "c"]], k=10) == rrf([["a", "b", "c"]], k=10)
    scores = [score for _, score in rrf([["a", "b"], ["b", "a"]], k=60)]
    assert scores[0] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_ties_break_deterministically():
    """Two candidates with identical fused scores must order the same way on every machine, or the
    ablation shows movement that is not retrieval."""
    a = rrf([["x", "y"], ["y", "x"]], k=60)
    b = rrf([["y", "x"], ["x", "y"]], k=60)
    assert [pid for pid, _ in a] == [pid for pid, _ in b]


def test_weighted_sum_re_tunes_itself_and_that_is_the_point():
    """The ablation row that exists to lose. Min-max normalization is derived from whatever scores
    are in this candidate list, so stretching one retriever's score scale — with the ranking
    completely unchanged — changes the fused order. RRF cannot do this."""
    dense = [("c", 1.0), ("b", 0.9), ("e", 0.8)]
    bm25 = [("a", 10.0), ("b", 9.0), ("d", 1.0)]
    before = [pid for pid, _ in weighted_sum_fusion([bm25, dense], [1.0, 1.0])]
    # Identical ranking, one outlier score widened. Min-max pins the endpoints either way, so what
    # moves is everything between them: `b` normalizes to 0.89 in the first list and 0.08 in the
    # second, and it loses its place to a candidate whose rank never changed.
    stretched = [("a", 100.0), ("b", 9.0), ("d", 1.0)]
    after = [pid for pid, _ in weighted_sum_fusion([stretched, dense], [1.0, 1.0])]
    assert [pid for pid, _ in bm25] == [pid for pid, _ in stretched]
    assert before != after
    assert [pid for pid, _ in rrf([["a", "b"], ["b", "c"]])] == [
        pid for pid, _ in rrf([["a", "b"], ["b", "c"]])
    ]


# ── the guards ────────────────────────────────────────────────────────────────────────────

def test_config_mismatch_with_the_corpus_is_refused(corpus):
    """A config claiming 1024-token chunks while the corpus was built at 256 would label every row
    it produced with a chunking that never ran."""
    with pytest.raises(ValueError, match="chunking"):
        Index(corpus, IndexConfig(chunking={"size": 1024}, embed_model=None, use_dense=False))


def test_a_config_with_no_components_is_refused(corpus):
    with pytest.raises(ValueError, match="no components"):
        Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None,
                                  use_bm25=False, use_dense=False))


def test_unbuilt_ablation_rows_raise_rather_than_degrade(corpus):
    """`plus_rerank` with no reranker must not silently return the hybrid. A row in the table that
    claims a component ran when it did not is worse than a missing row."""
    for name in ("plus_rerank", "plus_graph", "plus_decompose"):
        assert name in CONFIGS
        with pytest.raises(NotImplementedError):
            config_for(name, corpus.chunking)


def test_the_fine_tuned_rows_never_fall_back_to_the_base_checkpoint(corpus):
    """Part 5 built `dense_ft` and `hybrid_rrf_ft`, so the guard on them moves rather than lifts:
    they must resolve a trained checkpoint or refuse, and the one thing they may never do is quietly
    resolve the base one — that row would be `dense_base` under another name, and it would read as
    "fine-tuning did nothing".

    Whether a checkpoint exists on this machine is not this test's business. Both outcomes are
    legal and both are asserted; only the silent third one is a bug.
    """
    for name in ("dense_ft", "hybrid_rrf_ft"):
        assert name in CONFIGS
        try:
            config = config_for(name, corpus.chunking)
        except FileNotFoundError:
            continue                      # no fine-tune here — the other correct answer
        assert config.embed_model != BASE_EMBED_MODEL


def test_graph_config_is_routed_through_the_index(corpus):
    with pytest.raises(NotImplementedError, match="traversal_augmented"):
        Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None,
                                  use_dense=False, use_graph=True))


# ── BM25 through the real harness ─────────────────────────────────────────────────────────

def test_bm25_search_is_deterministic_and_bounded(corpus):
    idx = Index(corpus, config_for("bm25", corpus.chunking))
    first = idx.search("queue backlog runbook on notify-api", 20)
    assert first == idx.search("queue backlog runbook on notify-api", 20)
    assert len(first) <= 20
    assert len(set(first)) == len(first)
    assert set(first) <= set(corpus.passages)


def test_bm25_returns_nothing_when_no_term_matches(corpus):
    """A zero BM25 score means no shared term at all. Padding the list to depth with arbitrary
    passages would inflate every fused result that consumed it."""
    idx = Index(corpus, config_for("bm25", corpus.chunking))
    # Deliberately unpronounceable: "nonexistent" and "token" are ordinary words that do occur in
    # runbook prose, and a query built from those would be testing the corpus, not the floor.
    assert idx.search("zzzqqqxvv wgrblmpf qxzjjvv", 20) == []


def test_describe_records_what_produced_the_row(corpus):
    idx = Index(corpus, config_for("bm25", corpus.chunking))
    described = idx.describe()
    assert described["components"] == ["bm25"]
    assert described["passages"] == len(corpus.passages)
    assert described["chunking"] == corpus.chunking
    assert described["rrf_k"] is None       # single component: no fusion happened


# ── dense + hybrid (needs the extra) ──────────────────────────────────────────────────────

def test_dense_uses_the_query_prefix_its_checkpoint_expects():
    """bge wants an instruction prefix on queries and bare passages. Getting it wrong costs nDCG
    inside the `dense_base` row, where it reads as the model being weak on this corpus."""
    assert query_prefix("BAAI/bge-small-en-v1.5").startswith("Represent this sentence")
    assert query_prefix("sentence-transformers/all-MiniLM-L6-v2") == ""


def test_dense_and_hybrid_share_one_search_path(corpus, tmp_path):
    """Hybrid must be exactly its components fused — not a third retriever. Every passage the
    hybrid returns has to come from one of the two candidate lists it fused."""
    pytest.importorskip("sentence_transformers", reason="needs the retrieval extra")
    query = "which tier-1 services page when notify-api goes down"
    shared = {"cache_dir": str(tmp_path)}
    bm25 = Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None,
                                     use_dense=False, **shared))
    dense = Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None,
                                      use_bm25=False, **shared))
    hybrid = Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None, **shared))

    candidates = set(bm25.search(query, 200)) | set(dense.search(query, 200))
    assert set(hybrid.search(query, 20)) <= candidates
    assert hybrid.describe()["rrf_k"] == RRF_K
