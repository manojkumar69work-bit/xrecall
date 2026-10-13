"""The transfer check's own arithmetic: scoring goes through `xrecall_bench.metrics`, and the
report is built from the rows it was handed and nothing else."""

from __future__ import annotations

import csv

from scripts import transfer


def _ood():
    return {"name": "toy", "qrels": {"q1": {"a": 1}, "q2": {"b": 2, "c": 1}}}


def test_a_perfect_ranking_scores_one_and_a_miss_scores_zero():
    ood = _ood()
    perfect = transfer.score({"q1": ["a", "x"], "q2": ["b", "c"]}, ood)
    assert perfect == {"ndcg@10": 1.0, "recall@20": 1.0, "mrr": 1.0}
    miss = transfer.score({"q1": ["x"], "q2": ["y"]}, ood)
    assert miss == {"ndcg@10": 0.0, "recall@20": 0.0, "mrr": 0.0}


def test_graded_gains_reach_the_metric():
    """nfcorpus is graded: putting the grade-1 passage above the grade-2 one must cost nDCG."""
    ood = _ood()
    right = transfer.score({"q1": ["a"], "q2": ["b", "c"]}, ood)["ndcg@10"]
    wrong = transfer.score({"q1": ["a"], "q2": ["c", "b"]}, ood)["ndcg@10"]
    assert right == 1.0 and wrong < right


def test_the_report_has_one_row_per_set_and_config(tmp_path):
    rows = [{"set": s, "config": c, "queries": 2, "passages": 3, "ndcg@10": 0.5,
             "recall@20": 0.5, "mrr": 0.5, "passages_truncated_pct": 1.0,
             "pairs_truncated_pct": 2.0 if c.startswith("plus") else "", "search_p95_ms": ""}
            for s in ("a", "b") for c in transfer.CONFIGS]
    transfer.write_report(rows, tmp_path)
    written = list(csv.DictReader((tmp_path / "transfer.csv").open()))
    assert len(written) == 2 * len(transfer.CONFIGS)
    report = (tmp_path / "transfer.md").read_text()
    assert "plus_rerank" in report and "| config | a | b |" in report


def test_p95_is_nearest_rank():
    assert transfer._p95_ms([]) is None
    assert transfer._p95_ms([0.001] * 19 + [1.0]) == 1.0
