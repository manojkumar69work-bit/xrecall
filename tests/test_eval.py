"""The scoring path and the split routing (steps 3 and 4).

Two claims are defended here. First, that there is exactly ONE scoring path: `leaderboard.score`
expands gold through the fact table at call time and reports per family, so a retriever cannot be
flattered by how it was scored. Second, that the split is entity-disjoint — the single easiest way
to report a fake fine-tuning gain is to let a service name appear in both train and test.
"""

from __future__ import annotations

import pytest

from xrecall_bench import leaderboard, questions


class _Fixed:
    """A retriever with a fixed answer, so the scoring can be checked against hand arithmetic."""

    def __init__(self, ranking):
        self.ranking = ranking
        self.calls = []

    def search(self, query, k):
        self.calls.append((query, k))
        return self.ranking[:k]


# ── the scoring path ──────────────────────────────────────────────────────────────────────

def test_gold_is_expanded_at_scoring_time_not_read_from_the_question(corpus, qs):
    """The fact-level relevance function is what makes the labels free. If scoring ever read a
    stored passage list, pitfall 2 would be back and invisible."""
    q = next(q for q in qs if q.family == "procedure_lookup" and corpus.relevant_passages(q))
    gold = sorted(corpus.relevant_passages(q))
    results = leaderboard.score(_Fixed(gold), corpus, [q], k=20)
    row = results["families"]["procedure_lookup"]
    assert row["recall@20"] == 1.0
    assert row["mrr"] == 1.0


def test_a_perfect_retriever_scores_one_and_an_empty_one_scores_zero(corpus, qs):
    answerable = [q for q in qs if corpus.relevant_passages(q)][:40]
    for q in answerable:
        gold = sorted(corpus.relevant_passages(q))
        assert leaderboard.score(_Fixed(gold), corpus, [q], k=20)["macro"]["recall@20"] == 1.0
    assert leaderboard.score(_Fixed([]), corpus, answerable, k=20)["macro"]["recall@20"] == 0.0


def test_unanswerable_questions_are_excluded_rather_than_scored_as_misses(corpus, qs):
    """Family 8 has an empty gold set by construction. Folding it into retrieval metrics would drag
    every average down by however many of them the split happened to contain — a number that says
    nothing about the retriever."""
    unanswerable = [q for q in qs if q.family == "unanswerable"][:5]
    results = leaderboard.score(_Fixed([]), corpus, unanswerable, k=20)
    assert results["families"] == {}
    assert results["excluded_empty_gold"] == {"unanswerable": len(unanswerable)}
    assert "unanswerable" not in results["macro"]


def test_every_family_is_reported_separately(corpus, qs):
    """Per family, always. A macro number alone hides the two families where the later components
    are supposed to act."""
    results = leaderboard.score(_Fixed([]), corpus, qs, k=20)
    assert set(results["families"]) == set(questions.ALL_FAMILIES) - {"unanswerable"}


def test_gold_set_size_is_reported_next_to_recall(corpus, qs):
    """A family whose gold set exceeds k is unwinnable at that k, and without this column the
    ceiling reads as a model failure."""
    results = leaderboard.score(_Fixed([]), corpus, qs, k=5)
    for row in results["families"].values():
        assert row["gold_size_mean"] > 0
        assert 0.0 <= row["gold_exceeds_k_pct"] <= 100.0
    assert results["families"]["synthesis"]["gold_exceeds_k_pct"] > 0, (
        "synthesis exists to kill shallow k; at k=5 some of its gold sets must not fit"
    )


def test_the_macro_average_is_over_families_not_questions(corpus, qs):
    """Family sizes differ by 2x across a split, so a micro average would weight the result toward
    whichever family the generator happened to produce most of."""
    results = leaderboard.score(_Fixed([]), corpus, qs, k=20)
    from statistics import mean

    assert results["macro"]["recall@20"] == pytest.approx(
        mean(row["recall@20"] for row in results["families"].values())
    )


def test_scoring_asks_deep_enough_for_the_deepest_metric(corpus, qs):
    """recall@20 cannot be computed from a top-5 list. The depth is derived from the metrics, not
    passed in by a caller who might get it wrong."""
    retriever = _Fixed([])
    leaderboard.score(retriever, corpus, [q for q in qs if corpus.relevant_passages(q)][:1], k=5)
    assert retriever.calls[0][1] >= max(leaderboard.metrics.RECALL_KS)


# ── the split ─────────────────────────────────────────────────────────────────────────────

def test_split_routing_agrees_with_the_catalog(corpus, qs):
    """`split_by_entity_cohort` reads the team off the entity id so it needs no corpus; `cohort_of`
    reads it off the catalog. They must never disagree — the shortcut is only safe while a service
    id is exactly `{team}-{suffix}`."""
    splits = questions.split_by_entity_cohort(qs, seed=1)
    for split, rows in splits.items():
        for q in rows:
            assert questions.cohort_of(corpus, q) == split


def test_every_question_lands_in_exactly_one_split(qs):
    splits = questions.split_by_entity_cohort(qs, seed=1)
    routed = [q.question_id for rows in splits.values() for q in rows]
    assert sorted(routed) == sorted(q.question_id for q in qs)
    assert len(set(routed)) == len(routed)


def test_the_split_is_not_resampled_by_the_seed(qs):
    """The cohort boundary is inherited from X-World's TEAM_SPLITS so the Part 10 bridge is not
    contaminated. A seed that moved it would break that alignment silently."""
    a = questions.split_by_entity_cohort(qs, seed=1)
    b = questions.split_by_entity_cohort(qs, seed=999)
    assert {k: [q.question_id for q in v] for k, v in a.items()} == {
        k: [q.question_id for q in v] for k, v in b.items()
    }


def test_observed_ratios_are_reported_rather_than_targeted(qs):
    """The dev cohort is 3 teams of 12, so it is ~25% of the questions and not the 15% the ratio
    table asks for. That gap is a property of the entity partition, not a sampling bug, and the
    point of reporting both is that it stays visible."""
    ratios = questions.observed_ratios(questions.split_by_entity_cohort(qs, seed=1))
    assert sum(ratios.values()) == pytest.approx(1.0)
    assert ratios["train"] > ratios["dev"] > ratios["test"]
