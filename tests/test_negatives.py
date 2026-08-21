"""Hard-negative mining (Part 5, step 5).

The claim these tests defend is the one the fact table exists for: the filter must remove
*restatements of the answer* while keeping *near-duplicates of the question*. Lexically those two
are the same thing — a sibling runbook and a postmortem restating the threshold are both "the same
words about the same procedure" — and only fact-level provenance separates them. If the filter gets
it backwards in either direction, the fine-tune either trains against its own gold labels
(pitfall 8) or trains against random topical junk and measures nothing BM25 did not already do.

`mine_one` takes a candidate ranking rather than a retriever, so every assertion here is about a
specific passage rather than about whatever the baseline happened to retrieve that day. No test in
this file needs the retrieval extra.
"""

from __future__ import annotations

import pytest

from scripts.attack_relevance import strict_gold
from scripts.mine_negatives import MIN_PER_QUESTION, mine_one, passage_fact_kinds, run


@pytest.fixture(scope="module")
def fact_kinds(corpus):
    return passage_fact_kinds(corpus)


def _first(qs, family):
    for q in qs:
        if q.family == family:
            return q
    pytest.skip(f"no {family} question in the set")


# ── the two directions the filter must get right ──────────────────────────────────────────

def test_a_restated_gold_passage_is_dropped_as_a_false_negative(corpus, qs, fact_kinds):
    """A passage carrying a gold fact that an annotator would NOT have marked must be dropped.

    This is the whole point. The passage is not in the label file, it is topically identical, and
    it ranks high — so a miner without provenance hands it to the training loop as a negative and
    teaches the model that a correct answer is wrong.
    """
    for q in qs:
        gold = corpus.relevant_passages(q)
        restated = sorted(gold - strict_gold(corpus, q))
        if not restated:
            continue
        row = mine_one(corpus, q, restated[:1], fact_kinds=fact_kinds)
        assert row.negatives == []
        assert row.false_negatives == restated[:1]
        return
    pytest.fail("no question has a restated gold passage — the corpus stopped restating facts")


def test_a_sibling_runbook_survives_as_a_negative(corpus, qs, fact_kinds):
    """Near-identical wording, different service, different correct value — keep it.

    The near-duplicate trap only trains anything if these reach the loss function. A filter that
    dropped everything lexically close to the gold passage would remove exactly the negatives the
    corpus was built to produce.
    """
    q = _first(qs, "near_duplicate")
    gold = corpus.relevant_passages(q)
    gold_kinds = {corpus.facts[f].kind for f in q.gold_facts}
    siblings = [
        pid for pid, kinds in fact_kinds.items()
        if pid not in gold and kinds & gold_kinds and corpus.passages[pid].store == "runbooks"
    ]
    assert siblings, "no sibling runbook carries the same fact kind — check the fanout"
    row = mine_one(corpus, q, sorted(siblings)[:4], fact_kinds=fact_kinds)
    assert row.negatives, "sibling runbooks were filtered out; the trap cannot train anything"
    assert row.false_negatives == []


# ── the invariant: one relevance function ─────────────────────────────────────────────────

def test_no_negative_ever_carries_a_gold_fact(corpus, qs, fact_kinds):
    """Over every answerable question, with the full gold set fed in as candidates."""
    for q in qs:
        gold = corpus.relevant_passages(q)
        if not gold:
            continue
        candidates = sorted(gold) + sorted(corpus.passages)[:30]
        row = mine_one(corpus, q, candidates, fact_kinds=fact_kinds)
        assert not set(row.negatives) & gold, q.question_id
        assert set(row.false_negatives) <= gold, q.question_id


def test_the_dropped_counts_partition_the_candidate_list(corpus, qs, fact_kinds):
    """Every candidate is accounted for: labelled-gold, false negative, or available."""
    q = _first(qs, "causal_recall")
    candidates = sorted(corpus.relevant_passages(q)) + sorted(corpus.passages)[:40]
    row = mine_one(corpus, q, candidates, per_question=4, fact_kinds=fact_kinds)
    assert row.dropped_annotated + len(row.false_negatives) + row.available == row.candidates
    assert row.survivors == row.candidates - row.dropped_annotated


def test_the_rate_is_measured_over_the_whole_list_not_the_kept_prefix(corpus, qs, fact_kinds):
    """The per-question cap truncates what training sees and must not truncate the scan.

    Stopping at the cap would make the false-negative rate a property of how many negatives
    happened to rank above the first restatement, which is not a property of anything.
    """
    q = _first(qs, "procedure_lookup")
    gold = corpus.relevant_passages(q)
    restated = sorted(gold - strict_gold(corpus, q))
    if not restated:
        pytest.skip("this question's gold facts are stated once")
    negatives = [pid for pid in sorted(corpus.passages) if pid not in gold][:10]
    row = mine_one(corpus, q, negatives + restated, per_question=2, fact_kinds=fact_kinds)
    assert len(row.negatives) == 2
    assert len(row.false_negatives) == len(restated)


# ── shape of the output ───────────────────────────────────────────────────────────────────

def test_negatives_keep_the_baselines_ranking_order(corpus, qs, fact_kinds):
    q = _first(qs, "synthesis")
    gold = corpus.relevant_passages(q)
    candidates = [pid for pid in sorted(corpus.passages) if pid not in gold][:20]
    row = mine_one(corpus, q, candidates, per_question=5, fact_kinds=fact_kinds)
    assert row.negatives == candidates[:5]
    assert row.negative_ranks == [1, 2, 3, 4, 5]


def test_unanswerable_questions_are_excluded_rather_than_mined(corpus, qs, fact_kinds):
    """Family 8 has no gold fact, so it has no positive to pair a negative against. A contrastive
    batch built from one would be training the model that the right answer is nothing."""
    q = _first(qs, "unanswerable")
    assert corpus.relevant_passages(q) == set()
    assert mine_one(corpus, q, sorted(corpus.passages)[:20], fact_kinds=fact_kinds) is None


def test_positives_are_the_fact_expanded_gold_set(corpus, qs, fact_kinds):
    """The miner writes the positives so training never re-derives relevance from a second
    definition — the negatives file is self-contained against `Corpus.relevant_passages`."""
    q = _first(qs, "multi_hop_dependency")
    row = mine_one(corpus, q, sorted(corpus.passages)[:20], fact_kinds=fact_kinds)
    assert set(row.positives) == corpus.relevant_passages(q)


# ── the report ────────────────────────────────────────────────────────────────────────────

def test_run_reports_per_family_and_pools_the_rate(corpus, qs, fact_kinds):
    """A single false-negative rate hides the finding. Restatement is uneven across families —
    that is what the Part 3 attack measured — so the rate has to be uneven too, and the report
    has to show it per family."""
    class _Fixed:
        """Returns the gold set followed by filler. Not a retriever — a fixed ranking."""

        def __init__(self, corpus):
            self.filler = sorted(corpus.passages)[:20]
            self.corpus = corpus
            self.by_text = {q.text: q for q in qs}

        def search(self, query, k):
            q = self.by_text[query]
            gold = sorted(self.corpus.relevant_passages(q))
            return (gold + [p for p in self.filler if p not in set(gold)])[:k]

    subset = [
        q
        for family in ("procedure_lookup", "temporal_change", "unanswerable")
        for q in [x for x in qs if x.family == family][:20]
    ]
    result = run(corpus, subset, _Fixed(corpus), depth=20, per_question=8)
    assert "unanswerable" in result["overall"]["excluded_empty_gold"]
    assert set(result["per_family"]) <= {"procedure_lookup", "temporal_change"}
    for family, row in result["per_family"].items():
        assert row["questions"] > 0, family
        assert 0.0 <= row["false_negative_rate_batch"] <= 1.0, family
        assert 0.0 <= row["false_negative_rate_pool"] <= 1.0, family
    # procedure facts live in 3 passages each and changelog entries in exactly one, so the
    # restated-gold column must separate these two families rather than treat them alike.
    if len(result["per_family"]) == 2:
        assert (result["per_family"]["procedure_lookup"]["false_negative_rate_batch"]
                > result["per_family"]["temporal_change"]["false_negative_rate_batch"])


def test_thin_questions_are_counted_not_silently_accepted(corpus, qs, fact_kinds):
    """A training set padded with questions that yielded two negatives weights the loss toward
    whichever questions happened to retrieve deeply. The fill rate is how that gets noticed."""
    q = _first(qs, "policy_constraint")
    gold = corpus.relevant_passages(q)
    thin = [pid for pid in sorted(corpus.passages) if pid not in gold][:MIN_PER_QUESTION - 1]

    class _Thin:
        def search(self, query, k):
            return thin

    result = run(corpus, [q], _Thin(), depth=len(thin))
    assert result["overall"]["fill_rate"] == 0.0
    assert result["per_family"]["policy_constraint"]["below_min_pct"] == 100.0


def test_the_naive_batch_is_what_a_miner_without_the_fact_table_would_have_trained_on(
    corpus, qs, fact_kinds
):
    """The headline rate's numerator and denominator, both counted in the same pass.

    A restatement of the answer ranks high, so it lands inside the slots a miner keeps — that is
    the whole reason the batch rate is 3x the pool rate. This test builds that situation
    explicitly: the restated gold passage ranks first, the cap is small, and the two miners must
    disagree about exactly that one passage and nothing else.
    """
    for q in qs:
        gold = corpus.relevant_passages(q)
        restated = sorted(gold - strict_gold(corpus, q))
        if not restated:
            continue
        clean = [pid for pid in sorted(corpus.passages) if pid not in gold][:5]
        row = mine_one(corpus, q, restated[:1] + clean, per_question=3, fact_kinds=fact_kinds)
        # The naive miner spends one of its three slots on a passage that answers the question.
        assert row.naive_batch == restated[:1] + clean[:2]
        assert row.naive_false == restated[:1]
        # The filtered miner spends all three on passages that do not.
        assert row.negatives == clean[:3]
        return
    pytest.fail("no question has a restated gold passage — the corpus stopped restating facts")


def test_the_batch_rate_is_never_below_the_pool_rate(corpus, qs, fact_kinds):
    """Not a tautology — it is the claim that makes the batch denominator the right one.

    False negatives are relevant passages, so they rank above the filler. If this ever inverted,
    restatements would be ranking *below* the candidates no miner would use, and the pool rate
    would be the honest number instead.
    """
    class _Ranked:
        """Gold restatements first, then filler — the shape a real retriever produces."""

        def __init__(self, corpus):
            self.corpus = corpus
            self.by_text = {q.text: q for q in qs}
            self.filler = sorted(corpus.passages)[:40]

        def search(self, query, k):
            q = self.by_text[query]
            gold = self.corpus.relevant_passages(q)
            return (sorted(gold) + [p for p in self.filler if p not in gold])[:k]

    subset = [
        q
        for family in ("causal_recall", "near_duplicate", "procedure_lookup")
        for q in [x for x in qs if x.family == family][:15]
    ]
    result = run(corpus, subset, _Ranked(corpus), depth=40, per_question=8)
    o = result["overall"]
    assert o["false_negative_rate_batch"] >= o["false_negative_rate_pool"]
    assert o["false_negative_rate_batch"] > 0.0


def test_families_whose_facts_are_stated_once_are_reported_as_unaffected(corpus, qs, fact_kinds):
    """0.0% must be distinguishable from "not measured".

    A family whose facts live in one passage each cannot produce a false negative — the strict and
    fact-expanded gold sets are identical. Folding those zeros into a corpus-wide average would
    report a property of the family mix, so `run` names them instead.
    """
    class _Ranked:
        def __init__(self, corpus):
            self.corpus = corpus
            self.by_text = {q.text: q for q in qs}
            self.filler = sorted(corpus.passages)[:30]

        def search(self, query, k):
            q = self.by_text[query]
            gold = self.corpus.relevant_passages(q)
            return (sorted(gold) + [p for p in self.filler if p not in gold])[:k]

    subset = [
        q
        for family in ("temporal_change", "causal_recall")
        for q in [x for x in qs if x.family == family][:15]
    ]
    result = run(corpus, subset, _Ranked(corpus), depth=30, per_question=8)
    o = result["overall"]
    assert o["unaffected_families"] == ["temporal_change"]
    assert o["affected_families"] == ["causal_recall"]
    # The reported mean is over the affected families only.
    assert o["affected_rate_mean"] == (
        result["per_family"]["causal_recall"]["false_negative_rate_batch"]
    )
