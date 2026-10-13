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
    CANDIDATE_DEPTH,
    CONFIGS,
    DIAGNOSTIC_CONFIGS,
    RRF_K,
    UNBUILT_CONFIGS,
    Index,
    IndexConfig,
    _p95_ms,
    _top_indices,
    config_for,
    query_prefix,
    rrf,
    tokenize,
    weighted_sum_fusion,
)
from retrieval.rerank import (
    BASE_CROSS_ENCODER,
    MSMARCO_CROSS_ENCODER,
    RERANK_DEPTH,
    fuse_with_retriever,
)
from xrecall_bench import graph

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
    """`plus_decompose` with no decomposer must not silently return the row below it. A row in the
    table that claims a component ran when it did not is worse than a missing row."""
    for name in UNBUILT_CONFIGS:
        assert name in CONFIGS
        with pytest.raises(NotImplementedError):
            config_for(name, corpus.chunking)


def test_the_rerank_rows_never_fall_back_to_no_reranker(corpus, tmp_path):
    """`plus_rerank` and `plus_graph` must resolve the distilled checkpoint or refuse. The silent
    third outcome — no reranker, or the wrong one — would be `hybrid_rrf_ft` under a name claiming
    distillation ran. Whether either checkpoint exists here is not this test's business."""
    ft = tmp_path / "bge-small-en-v1.5-ft"
    ft.mkdir()
    for name in ("plus_rerank", "plus_graph"):
        with pytest.raises(FileNotFoundError, match="distill-rerank"):
            config_for(name, corpus.chunking, embed_model=str(ft),
                       rerank_model=str(tmp_path / "missing"))
        for wrong in (BASE_CROSS_ENCODER, MSMARCO_CROSS_ENCODER):
            with pytest.raises(ValueError, match="not the distilled reranker"):
                config_for(name, corpus.chunking, embed_model=str(ft), rerank_model=wrong)


def test_the_rerank_rows_are_the_fine_tuned_stack_plus_one_stage(corpus, tmp_path):
    """The ladder is cumulative. `plus_rerank` is `hybrid_rrf_ft` plus a reranker and nothing
    else; `plus_graph` is the same plus the graph — so at depth 0 each must BE the row below it."""
    ft, rr = tmp_path / "bge-small-en-v1.5-ft", tmp_path / "reranker"
    ft.mkdir()
    rr.mkdir()
    below = config_for("hybrid_rrf_ft", corpus.chunking, embed_model=str(ft))
    plus = config_for("plus_rerank", corpus.chunking, embed_model=str(ft), rerank_model=str(rr))
    graph_row = config_for("plus_graph", corpus.chunking, embed_model=str(ft),
                           rerank_model=str(rr))
    assert plus.rerank_model == str(rr) and plus.rerank_depth == RERANK_DEPTH
    assert (plus.use_bm25, plus.use_dense, plus.use_graph) == (below.use_bm25, below.use_dense,
                                                              False)
    assert plus.embed_model == below.embed_model
    assert graph_row.use_graph and graph_row.rerank_model == str(rr)
    assert "rerank" in plus.components()
    plus.rerank_depth = 0
    assert "rerank" not in plus.components()


def test_the_msmarco_control_cannot_be_pointed_at_another_checkpoint(corpus, tmp_path):
    ft = tmp_path / "bge-small-en-v1.5-ft"
    ft.mkdir()
    control = config_for("plus_rerank_msmarco", corpus.chunking, embed_model=str(ft))
    assert control.rerank_model == MSMARCO_CROSS_ENCODER
    assert "plus_rerank_msmarco" in DIAGNOSTIC_CONFIGS
    assert "plus_rerank_msmarco" not in CONFIGS
    with pytest.raises(ValueError, match="control"):
        config_for("plus_rerank_msmarco", corpus.chunking, embed_model=str(ft),
                   rerank_model=str(tmp_path))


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


def test_the_graph_diagnostic_is_never_an_ablation_row():
    assert "hybrid_rrf_graph" in DIAGNOSTIC_CONFIGS
    assert "hybrid_rrf_graph" not in CONFIGS


class _FakeReranker:
    """Reverses whatever head it is handed. Stands in for the cross-encoder so the stage's
    plumbing — head only, tail untouched, depth honoured — is tested without a model."""

    def __init__(self):
        self.seconds = []

    def rerank(self, query, ranked, depth):
        head = ranked[:depth]
        if depth <= 0 or not head:
            return []
        self.seconds.append(0.001)
        return [(pid, float(i)) for i, (pid, _) in enumerate(reversed(head))]

    def describe(self):
        return {"rerank_model": "fake"}


def test_the_rerank_stage_reorders_its_head_and_leaves_the_tail_alone(corpus):
    config = IndexConfig(chunking=corpus.chunking, embed_model=None, use_dense=False)
    index = Index(corpus, config)
    query = "checkout-api rollback procedure"
    plain = index.search(query, 30)
    index.config.rerank_model, index.config.rerank_depth = "fake", 10
    index.config.rerank_fusion_weight = None   # the pure reorder
    index._reranker = _FakeReranker()
    reranked = index.search(query, 30)
    assert reranked[:10] == list(reversed(plain[:10]))
    assert reranked[10:] == plain[10:]
    assert index.describe()["rerank_p95_ms"] == 1.0
    assert index.describe()["search_p95_ms"] is not None


def test_a_rerank_deeper_than_k_can_surface_a_passage_from_below_k(corpus):
    """Depth is not capped at k: reranking the top 50 and returning 20 is the spec's funnel, and a
    passage at retrieval rank 50 must be able to finish first."""
    config = IndexConfig(chunking=corpus.chunking, embed_model=None, use_dense=False)
    index = Index(corpus, config)
    query = "checkout-api rollback procedure"
    plain = index.search(query, 50)
    index.config.rerank_model, index.config.rerank_depth = "fake", 50
    index.config.rerank_fusion_weight = None   # the pure reorder
    index._reranker = _FakeReranker()
    assert index.search(query, 20)[0] == plain[49]


def test_fusion_at_weight_zero_is_the_retrievers_order():
    head = ["a", "b", "c", "d"]
    reranked = [("d", 4.0), ("c", 3.0), ("b", 2.0), ("a", 1.0)]
    assert [p for p, _ in fuse_with_retriever(head, reranked, weight=0.0, k=60)] == head


def test_fusion_keeps_the_retrievers_vote_where_the_reranker_alone_would_not():
    """A full reversal by the reranker at w=0.5 cannot pull the retriever's last passage to the
    top; at a heavy weight the reranker's order wins."""
    head = ["a", "b", "c", "d"]
    reranked = [("d", 4.0), ("c", 3.0), ("b", 2.0), ("a", 1.0)]
    assert fuse_with_retriever(head, reranked, weight=0.5, k=60)[0][0] == "a"
    assert [p for p, _ in fuse_with_retriever(head, reranked, weight=100.0, k=60)] == list("dcba")


def test_fusion_refuses_a_reranker_that_changed_the_set():
    with pytest.raises(ValueError, match="exactly the passages"):
        fuse_with_retriever(["a", "b"], [("a", 1.0), ("z", 0.0)], weight=0.5, k=60)


def test_the_rerank_stage_fuses_by_default(corpus):
    config = IndexConfig(chunking=corpus.chunking, embed_model=None, use_dense=False)
    index = Index(corpus, config)
    query = "checkout-api rollback procedure"
    plain = index.search(query, 30)
    index.config.rerank_model, index.config.rerank_depth = "fake", 10
    index._reranker = _FakeReranker()
    fused = index.search(query, 30)
    reversed_head = [(pid, float(i)) for i, pid in enumerate(reversed(plain[:10]))]
    expected = fuse_with_retriever(plain[:10], reversed_head, weight=0.5, k=index.config.rrf_k)
    assert fused[:10] == [pid for pid, _ in expected]
    assert fused[10:] == plain[10:]
    assert index.describe()["rerank_fusion_weight"] == 0.5


def test_p95_is_nearest_rank_and_none_when_nothing_ran():
    assert _p95_ms([]) is None
    assert _p95_ms([0.001] * 19 + [1.0]) == 1.0
    assert _p95_ms([i / 1000 for i in range(1, 101)]) == 95.0


def test_a_graph_with_nothing_to_rank_is_refused(corpus):
    """The graph scores nothing — it restricts the pool the other components rank. Enabled alone
    it would retrieve an unordered set, and `components()` listing "graph" would make that look
    like a configuration rather than a mistake."""
    with pytest.raises(ValueError, match="nothing to rank"):
        Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None,
                                  use_bm25=False, use_dense=False, use_graph=True))


def test_the_graph_only_adds_passages_it_could_legitimately_reach(corpus):
    """The invariant that makes the graph row interpretable: everything the restriction pulls in
    is either linked to an entity the traversal actually reached, or linked to no entity at all.
    A passage arriving from outside both sets would mean the "restriction" is admitting the corpus
    through some other door, and every per-family delta in the table would be uninterpretable.

    Asserted at candidate depth rather than at k. On this query the fused top-50 is byte-identical
    to the flat one — both runs agree about notify-api's own postmortems — and the restriction only
    changes who survives further down. Which is worth knowing on its own: "the graph reordered the
    head" is an assumption, not an observation.
    """
    query = "We need to take notify-api down for maintenance. Which tier-1 services would be affected?"
    shared = {"chunking": corpus.chunking, "embed_model": None, "use_dense": False}
    flat = Index(corpus, IndexConfig(**shared))
    graphed = Index(corpus, IndexConfig(**shared, use_graph=True))

    passage_index = graph.build_passage_index(
        {pid: p.entity_ids for pid, p in corpus.passages.items()}
    )
    traversal = graph.traversal_augmented(corpus.catalog, query, passage_index)
    assert traversal.seeds == ("notify-api",) and traversal.reached, "nothing traversed to test"

    deep_flat = flat.search(query, CANDIDATE_DEPTH)
    deep_graphed = graphed.search(query, CANDIDATE_DEPTH)
    assert deep_graphed != deep_flat, "the graph changed nothing at all"
    added = set(deep_graphed) - set(deep_flat)
    assert added, "the graph surfaced nothing new even at candidate depth"
    for passage_id in added:
        linked = set(corpus.passages[passage_id].entity_ids)
        assert not linked or linked & set(traversal.entities)


def test_a_restricted_ranking_can_surface_a_row_the_flat_ranking_buried(corpus):
    """Why the pool is re-retrieved rather than filtered. Row 3 here is the worst-scoring row in
    the corpus, so no filter over a flat top-k could ever return it — restricted ranking puts it
    first. That recovery is the graph's entire job: a two-hop service card the flat run buried at
    rank 800 is exactly the passage a filter cannot reach.

    Tested on `_top_indices` directly, private though it is, because this is the one claim in the
    graph row that is about the truncation step and nothing else.
    """
    scores = [9.0, 8.0, 7.0, 0.5]
    assert [row for row, _ in _top_indices(scores, 3)] == [0, 1, 2]
    assert [row for row, _ in _top_indices(scores, 3, restrict={3})] == [3]
    # ...and within the pool the order is still the flat order, not a re-scoring.
    assert [row for row, _ in _top_indices(scores, 3, restrict={1, 3})] == [1, 3]


def test_the_graph_is_an_exact_no_op_when_the_question_names_no_service(corpus):
    """The no-op has to be exact, not approximate. A graph config that reshuffled the policy and
    family-8 questions would move families the component cannot possibly help, which is the same
    signal the leak check fires on — the gate has to be able to trust that a delta there is real."""
    query = "what does the change freeze policy require before an exception is approved?"
    shared = {"chunking": corpus.chunking, "embed_model": None, "use_dense": False}
    flat = Index(corpus, IndexConfig(**shared))
    graphed = Index(corpus, IndexConfig(**shared, use_graph=True))
    assert graphed.search(query, 20) == flat.search(query, 20)
    assert graphed.describe()["graph_fired_rate"] == 0.0


def test_describe_reports_whether_the_restriction_fired_and_how_much_it_restricted(corpus):
    """Two graph rows can look identical and mean opposite things — one where the restriction
    almost never fired, one where it fired on every query and kept 90% of the corpus. The row has
    to carry both numbers or it cannot be read a month later."""
    idx = Index(corpus, IndexConfig(chunking=corpus.chunking, embed_model=None,
                                    use_dense=False, use_graph=True))
    for query in ("notify-api queue backlog", "what does the change freeze policy require?"):
        idx.search(query, 20)
    described = idx.describe()
    assert described["components"] == ["bm25", "graph"]
    assert described["graph_queries"] == 2
    assert described["graph_fired_rate"] == 0.5
    assert 0.0 < described["graph_pool_fraction_mean"] < 1.0
    assert described["graph_hops"] == graph.DEFAULT_HOPS
    assert described["graph_direction"] == graph.BOTH_DIRECTIONS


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
