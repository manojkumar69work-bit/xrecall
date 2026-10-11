"""Part 6 — the reranker's training loop and its evaluation gate, minus the model.

The loss and the forward pass are proved by running them. Everything around them is plain Python
and is where a distilled reranker goes quietly wrong: a family excluded in the report but not in the
batches, pair indices that point at the wrong passage, a fidelity metric that scores a constant
model above chance, or a sweep whose identity row is never compared to anything.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pytest

from eval import run_eval
from scripts.collect_judgments import MAX_DISAGREEMENT
from scripts.train_reranker import (
    EXCLUDED_FAMILIES,
    NDCG_K,
    RankPair,
    agreement_verdicts,
    cross_pairs,
    cross_query_negatives,
    exclude_families,
    fidelity,
    group_by_query,
    holdout_split,
    lr_factor,
    query_blindness,
    read_agreement,
    retriever_floor,
    step_batches,
    summarize,
    swap_weight,
)

ROOT = Path(__file__).resolve().parents[1]


def pair(qid="q1", family="near_duplicate", high="a", low="b", weight=1.0,
         reorders=False, rank_high=1, rank_low=2, teams=()) -> RankPair:
    return RankPair(question_id=qid, family=family, query=f"query {qid}", high=high, low=low,
                    rank_high=rank_high, rank_low=rank_low, weight=weight,
                    reorders_retriever=reorders, inverts_gold=False, teams=teams)


# ── exclusion ─────────────────────────────────────────────────────────────────────────────────
def test_an_excluded_family_is_removed_whole_and_nothing_else_is():
    pairs = [pair("q1", "synthesis"), pair("q2", "near_duplicate"), pair("q3", "synthesis")]
    kept, excluded = exclude_families(pairs, ("synthesis",))
    assert [p.question_id for p in kept] == ["q2"]
    assert {p.question_id for p in excluded} == {"q1", "q3"}


def test_the_report_describes_what_trains_and_what_was_left_out_separately():
    pairs = [pair(f"q{i}", "synthesis" if i % 2 else "temporal_change") for i in range(40)]
    stats = summarize([], pairs, {"records": 40}, {"drops": {}, "depths": {}},
                      exclude=("synthesis",))
    assert stats["all"]["pairs"] == 40
    assert stats["excluded"]["pairs"] == 20
    assert stats["train"]["pairs"] + stats["holdout"]["pairs"] == 20
    assert "synthesis" in stats["families"]          # the family rows stay the whole picture


def test_synthesis_is_the_family_left_out():
    """The decision this file encodes. Changing it changes what `plus_rerank` means."""
    assert EXCLUDED_FAMILIES == ("synthesis",)
    assert run_eval.UNTRAINED_RERANK_FAMILIES == EXCLUDED_FAMILIES


# ── the agreement gate, on the families that train ────────────────────────────────────────────
def test_every_family_must_pass_on_its_own_and_a_missing_one_fails():
    verdict = agreement_verdicts({"a": 0.02, "b": 0.11}, ["a", "b", "c"], 0.10)
    assert verdict == {"a": True, "b": False, "c": False}


def test_the_agreement_file_is_read_per_family_and_the_pooled_row_ignored(tmp_path):
    path = tmp_path / "agreement.csv"
    path.write_text("scope,family,disagreement\noverall,,0.1055\nfamily,synthesis,0.4058\n"
                    "family,temporal_change,0.0052\n")
    assert read_agreement(path) == {"synthesis": 0.4058, "temporal_change": 0.0052}


def test_the_committed_agreement_passes_once_synthesis_is_out():
    """Against the real gate file: every remaining family passes, and synthesis would not."""
    path = ROOT / "results" / "teacher_agreement.csv"
    if not path.exists():
        pytest.skip("no committed teacher_agreement.csv")
    disagreement = read_agreement(path)
    kept = sorted(f for f in disagreement if f not in EXCLUDED_FAMILIES)
    assert all(agreement_verdicts(disagreement, kept, MAX_DISAGREEMENT).values())
    assert not agreement_verdicts(disagreement, ["synthesis"], MAX_DISAGREEMENT)["synthesis"]


# ── grouping and batching ─────────────────────────────────────────────────────────────────────
def test_a_group_points_every_pair_at_the_right_passages():
    pairs = [pair("q1", high="p3", low="p1"), pair("q1", high="p3", low="p2"),
             pair("q1", high="p2", low="p1", weight=0.5), pair("q2", high="x", low="y")]
    groups = group_by_query(pairs)
    assert [g.question_id for g in groups] == ["q1", "q2"]
    g = groups[0]
    assert g.pids == ("p1", "p2", "p3")
    assert [(g.pids[h], g.pids[lo]) for h, lo in zip(g.hi, g.lo)] == [
        ("p3", "p1"), ("p3", "p2"), ("p2", "p1")]
    assert g.weight == (1.0, 1.0, 0.5)


def test_a_group_knows_the_teachers_top_in_rank_order():
    pairs = [pair("q1", high="p3", low="p1", rank_high=1, rank_low=3),
             pair("q1", high="p2", low="p1", rank_high=2, rank_low=3),
             pair("q1", high="p1", low="p4", rank_high=3, rank_low=4)]
    (g,) = group_by_query(pairs, top=2)
    assert [g.pids[i] for i in g.top] == ["p3", "p2"]
    assert g.top_ranks == (1, 2)


def _two_queries():
    return group_by_query([
        pair("q1", high="a1", low="a2", rank_high=1, rank_low=2),
        pair("q1", high="a2", low="shared", rank_high=2, rank_low=3),
        pair("q2", high="shared", low="b1", rank_high=1, rank_low=2),
        pair("q2", high="b1", low="b2", rank_high=2, rank_low=3),
    ], top=2)


def test_a_cross_query_negative_comes_from_another_querys_top_and_was_not_retrieved_here():
    """`shared` is in q2's top but was retrieved for q1, so it can never be q1's negative: the
    retriever, not the gold, decides what counts as foreign."""
    negatives = cross_query_negatives(_two_queries(), per_query=8, seed=1, epoch=1)
    assert set(negatives["q1"]) == {"b1"}
    assert set(negatives["q2"]) == {"a1", "a2"}


def test_the_negatives_are_fixed_by_seed_and_epoch_and_capped():
    groups = group_by_query([pair(f"q{i}", high=f"h{i}", low=f"l{i}") for i in range(30)])
    first = cross_query_negatives(groups, per_query=4, seed=1, epoch=1)
    assert all(len(v) == 4 for v in first.values())
    assert first == cross_query_negatives(groups, per_query=4, seed=1, epoch=1)
    assert first != cross_query_negatives(groups, per_query=4, seed=1, epoch=2)


def test_every_top_passage_outranks_every_negative_weighted_as_a_swap_out_of_the_window():
    g = _two_queries()[0]
    hi, lo, weight = cross_pairs(g, 2)
    n = len(g.pids)
    assert list(zip(hi, lo)) == [(t, n + k) for t in g.top for k in range(2)]
    assert weight == [swap_weight(r, NDCG_K + 1) for r in g.top_ranks for _ in range(2)]
    assert weight[0] == pytest.approx(1.0)


def test_a_score_that_ignores_the_query_is_fully_blind_and_one_that_reads_it_is_not():
    passage_prior = [[3.0, 2.0, 1.0], [5.0, 1.0, 0.0]]
    assert query_blindness(passage_prior, passage_prior) == 1.0
    assert query_blindness([[3.0, 2.0, 1.0]], [[1.0, 2.0, 3.0]]) == -1.0
    assert query_blindness([[1.0, 1.0, 1.0]], [[1.0, 1.0, 1.0]]) == 1.0
    assert query_blindness([], []) is None


def test_the_batches_are_a_partition_fixed_by_seed_and_epoch():
    groups = group_by_query([pair(f"q{i:02d}") for i in range(10)])
    first = step_batches(groups, 4, seed=1, epoch=1)
    assert [len(b) for b in first] == [4, 4, 2]
    assert sorted(g.question_id for b in first for g in b) == sorted(g.question_id for g in groups)
    assert first == step_batches(groups, 4, seed=1, epoch=1)
    assert first != step_batches(groups, 4, seed=1, epoch=2)


def test_the_learning_rate_warms_up_peaks_at_one_and_decays_to_zero():
    factors = [lr_factor(s, 100, 10) for s in range(100)]
    assert factors[0] == pytest.approx(0.1)
    assert max(factors) == pytest.approx(1.0)
    assert factors[9] == pytest.approx(1.0)
    assert lr_factor(100, 100, 10) == 0.0
    assert all(a >= b for a, b in itertools.pairwise(factors[10:]))


# ── fidelity ──────────────────────────────────────────────────────────────────────────────────
PAIRS = [pair(high="a", low="b", weight=3.0), pair(high="b", low="c", weight=1.0)]


def test_a_constant_scorer_is_exactly_chance():
    assert fidelity(lambda q, p: 0.0, PAIRS) == {"weighted": 0.5, "unweighted": 0.5}


def test_the_teachers_own_order_is_perfect_and_its_reverse_is_zero():
    rank = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert fidelity(lambda q, p: rank[p], PAIRS)["weighted"] == 1.0
    assert fidelity(lambda q, p: -rank[p], PAIRS)["weighted"] == 0.0


def test_fidelity_is_weighted_by_the_pair_weight():
    scores = {"a": 2.0, "b": 1.0, "c": 5.0}           # gets (a,b) right, (b,c) wrong
    out = fidelity(lambda q, p: scores[p], PAIRS)
    assert out == {"weighted": 0.75, "unweighted": 0.5}


def test_the_floor_is_the_retrievers_agreement_with_the_teacher():
    pairs = [pair(weight=3.0, reorders=False), pair(weight=1.0, reorders=True)]
    assert retriever_floor(pairs) == 0.75
    assert retriever_floor([]) is None


def test_the_holdout_never_shares_a_query_with_training_after_exclusion():
    teams = ("payments", "checkout", "search", "identity", "media", "ledger", "inventory")
    pairs = [pair(f"q{i}", "synthesis" if i % 3 == 0 else "causal_recall", teams=(teams[i % 7],))
             for i in range(200)]
    kept, _ = exclude_families(pairs, EXCLUDED_FAMILIES)
    train, holdout = holdout_split(kept)
    assert holdout
    assert not {p.question_id for p in train} & {p.question_id for p in holdout}
    assert all(p.family != "synthesis" for p in train + holdout)


# ── the loss, on real torch ───────────────────────────────────────────────────────────────────
def test_per_query_losses_scaled_by_weight_share_sum_to_the_whole_step_loss():
    """The trainer backpropagates one query at a time to fit in memory. That is only the same
    experiment if the pieces add up to the loss over the whole step."""
    torch = pytest.importorskip("torch")
    from scripts.train_reranker import weighted_ranknet

    scores = torch.tensor([0.3, -1.2, 2.0, 0.5, 0.1])
    queries = [([0, 0], [1, 2], [1.0, 0.25]), ([3], [4], [0.5])]   # query 2 offset by 3
    hi = [h for q in queries for h in q[0]]
    lo = [low for q in queries for low in q[1]]
    w = [x for q in queries for x in q[2]]
    whole = weighted_ranknet(scores, torch.tensor(hi), torch.tensor(lo), torch.tensor(w))
    total = sum(w)
    pieces = sum(weighted_ranknet(scores, torch.tensor(h), torch.tensor(lo_), torch.tensor(w_))
                 * (sum(w_) / total) for h, lo_, w_ in queries)
    assert pieces.item() == pytest.approx(whole.item())


def test_the_loss_prefers_the_teachers_order_and_ignores_zero_weight_pairs():
    torch = pytest.importorskip("torch")
    from scripts.train_reranker import weighted_ranknet

    hi, lo = torch.tensor([0, 1]), torch.tensor([1, 2])
    right = torch.tensor([3.0, 2.0, 1.0])
    wrong = torch.tensor([1.0, 2.0, 3.0])
    w = torch.tensor([1.0, 1.0])
    assert weighted_ranknet(right, hi, lo, w) < weighted_ranknet(wrong, hi, lo, w)
    expected = torch.nn.functional.softplus(torch.tensor(-1.0))
    assert torch.isclose(weighted_ranknet(right, hi, lo, w), expected)
    only_first = torch.tensor([1.0, 0.0])
    a = weighted_ranknet(torch.tensor([3.0, 2.0, 99.0]), hi, lo, only_first)
    b = weighted_ranknet(torch.tensor([3.0, 2.0, -99.0]), hi, lo, only_first)
    assert torch.isclose(a, b)


# ── the eval plan and the rerank gate ─────────────────────────────────────────────────────────
def _args(**kw):
    base = {"graph_sweep": False, "rerank_sweep": False, "rerank_depth": None,
            "graph_hops": None, "graph_direction": None}
    return argparse.Namespace(**{**base, **kw})


def test_a_rerank_sweep_scores_each_rerank_config_once_per_depth_and_the_rest_once():
    plan = run_eval._plan_runs(["hybrid_rrf_ft", "plus_rerank"], _args(rerank_sweep=True))
    assert [(p["config"], p["rerank_depth"]) for p in plan] == [
        ("hybrid_rrf_ft", None), *[("plus_rerank", d) for d in run_eval.RERANK_DEPTHS]]
    assert plan[1]["label"] == "plus_rerank depth=0"


def test_a_graph_sweep_does_not_sweep_the_reranker_control():
    plan = run_eval._plan_runs(["plus_rerank_msmarco", "hybrid_rrf_graph"],
                               _args(graph_sweep=True))
    assert sum(p["config"] == "plus_rerank_msmarco" for p in plan) == 1
    assert sum(p["config"] == "hybrid_rrf_graph" for p in plan) == len(run_eval.GRAPH_SWEEP)


def _rrun(config, depth, ndcg: dict) -> dict:
    families = {f: {"ndcg@10": v} for f, v in ndcg.items()}
    label = config if depth is None else f"{config} depth={depth}"
    macro = sum(ndcg.values()) / len(ndcg)
    return {"config": config, "label": label, "rerank_depth": depth,
            "results": {"families": families, "macro": {"ndcg@10": macro}},
            "described": {"rerank_depth": depth, "search_p95_ms": 5.0,
                          "rerank_p95_ms": None if not depth else 40.0}}


def test_an_identity_row_equal_to_its_base_passes(capsys):
    base = {"near_duplicate": 0.5, "synthesis": 0.4}
    runs = [_rrun("hybrid_rrf_ft", None, base), _rrun("plus_rerank", 0, base),
            _rrun("plus_rerank", 50, {"near_duplicate": 0.6, "synthesis": 0.38})]
    assert run_eval._report_rerank_verdict(runs) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "never trained on" in out          # synthesis is labelled a transfer number


def test_an_identity_row_that_differs_from_its_base_fails(capsys):
    runs = [_rrun("hybrid_rrf_ft", None, {"near_duplicate": 0.5}),
            _rrun("plus_rerank", 0, {"near_duplicate": 0.5001})]
    assert run_eval._report_rerank_verdict(runs) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_reranker_that_does_not_help_is_reported_and_not_failed(capsys):
    base = {"near_duplicate": 0.5}
    runs = [_rrun("hybrid_rrf_ft", None, base),
            _rrun("plus_rerank", 50, {"near_duplicate": 0.45}),
            _rrun("plus_rerank_msmarco", 50, {"near_duplicate": 0.55})]
    assert run_eval._report_rerank_verdict(runs) == 0
    assert "did not beat a free checkpoint" in capsys.readouterr().out
