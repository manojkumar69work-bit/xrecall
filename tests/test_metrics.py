"""Layers 2, 3 and 4 — end-to-end, grounding, abstention.

The retrieval layer is checked by `test_eval.py`; this file is about the three layers that
score an ANSWER, and almost every test here defends a convention rather than a formula. The
formulas are four lines each. The conventions are where an end-to-end table gets quietly
flattering: vacuous precision over an empty answer, a grounding rate computed over prose
nobody checked, abstentions excluded from the questions they were meant to answer, and a
judged number one aggregation away from the headline.

Hand arithmetic wherever a real corpus is not needed, so a failure points at the change that
caused it and not at the generator.
"""

from __future__ import annotations

import pytest

from xrecall_bench import metrics, questions


def _pred(answer=None, cited=(), abstained=False, claims=None) -> dict:
    pred = {"answer": answer, "cited_passage_ids": list(cited), "abstained": abstained}
    if claims is not None:
        pred["claims"] = claims
    return pred


def _by_id(qs_list, predictions) -> dict:
    return dict(zip([q.question_id for q in qs_list], predictions, strict=True))


# ── layer 2: end-to-end ───────────────────────────────────────────────────────────────────

def test_set_f1_matches_hand_arithmetic():
    p, r, f1 = metrics.set_f1({"a", "b", "c"}, {"b", "c", "d", "e"})
    assert (p, r) == (2 / 3, 2 / 4)
    assert f1 == pytest.approx(2 * (2 / 3) * 0.5 / ((2 / 3) + 0.5))


def test_an_empty_answer_is_not_vacuously_precise():
    """No false positives is technically perfect precision. A system that answers nothing is
    not a precise system, and `false_abstain_rate` is where answering nothing shows up."""
    assert metrics.set_f1(set(), {"a", "b"}) == (0.0, 0.0, 0.0)


def test_family_7_scores_the_status_and_not_just_the_item_ids():
    """"...and which are still open" is half of family 7's question. Every id found and every
    status backwards is a 0, and `ids_only_f1` is what says which half failed."""
    gold = {"ai-1": "open", "ai-2": "done"}
    swapped = {"ai-1": "done", "ai-2": "open"}
    assert metrics.set_f1(swapped, gold)[2] == 0.0
    assert metrics.set_f1(metrics._ids_only(swapped), metrics._ids_only(gold))[2] == 1.0


def test_exact_match_does_not_accept_one_for_true():
    """`True == 1` in Python, so a family-6 answerer returning 1 would score correct and one
    returning "yes" would score wrong — same intent, two marks, decided by formatting."""
    assert metrics.exact_match(True, True)
    assert not metrics.exact_match(1, True)
    assert not metrics.exact_match("yes", True)
    assert metrics.exact_match(False, False)
    assert not metrics.exact_match(0, False)


# ── layer 3: grounding ────────────────────────────────────────────────────────────────────

def test_an_uncited_answer_has_zero_citation_precision():
    assert metrics.citation_prf([], {"p1"}) == (0.0, 0.0, 0.0)


def test_duplicate_citations_do_not_change_precision():
    """Citing the same passage three times changes the denominator without changing what the
    answer was grounded in."""
    assert metrics.citation_prf(["p1", "p1", "p1"], {"p1", "p2"}) == \
        metrics.citation_prf(["p1"], {"p1", "p2"})


def test_unsupported_claims_are_decided_by_the_fact_table(corpus):
    """The strict check, and the reason provenance was built: no entailment model anywhere."""
    fact = next(f for f in corpus.facts.values() if f.passage_ids)
    other = next(
        p for p in corpus.passages
        if p not in fact.passage_ids
    )
    claim = [{"fact_id": fact.fact_id, "text": "..."}]
    assert metrics.unsupported_claim_rate(claim, [fact.passage_ids[0]], corpus) == 0.0
    assert metrics.unsupported_claim_rate(claim, [other], corpus) == 1.0


def test_a_fact_restated_elsewhere_supports_a_claim_citing_either_passage(corpus):
    """The grounding twin of pitfall 2: the same fact lives in the runbook and in the
    postmortem that found it, and citing either one grounds the claim."""
    fact = next(f for f in corpus.facts.values() if len(f.passage_ids) > 1)
    claim = [{"fact_id": fact.fact_id, "text": "..."}]
    for pid in fact.passage_ids:
        assert metrics.unsupported_claim_rate(claim, [pid], corpus) == 0.0


def test_prose_claims_are_excluded_from_the_rate_rather_than_counted_as_supported(corpus):
    """A rate over nothing printed as 0.0 reads as "nothing unsupported" when the honest
    statement is "nothing was checked" — and averaging prose in would be a judge in the
    headline wearing a percentage sign."""
    prose = [{"fact_id": None, "text": "the team seemed happy with the rollout"}]
    assert metrics.unsupported_claim_rate(prose, ["p1"], corpus) is None
    breakdown = metrics.unsupported_claims(prose, ["p1"], corpus)
    assert breakdown["unjudgeable"] == 1 and breakdown["checkable"] == 0


def test_an_unknown_fact_id_counts_as_unsupported_and_is_reported_separately(corpus):
    claim = [{"fact_id": "fact:does-not-exist", "text": "..."}]
    breakdown = metrics.unsupported_claims(claim, ["p1"], corpus)
    assert breakdown["rate"] == 1.0
    assert breakdown["unknown_fact_ids"] == 1


# ── layer 4: abstention ───────────────────────────────────────────────────────────────────

def test_abstention_pr_always_arrives_with_the_false_abstain_rate(corpus, qs):
    """The pairing is enforced, not requested: a caller cannot obtain the P/R without it."""
    sample = [q for q in qs if q.family == "unanswerable"][:4] + \
             [q for q in qs if q.family == "procedure_lookup"][:4]
    preds = _by_id(sample, [_pred(abstained=True) for _ in sample])
    assert "false_abstain_rate" in metrics.abstention_prf(preds, sample)


def test_abstaining_on_everything_wins_recall_and_loses_the_paired_number(corpus, qs):
    """The whole reason both numbers are reported. Recall 1.0 here is not a result."""
    sample = [q for q in qs if q.family == "unanswerable"][:5] + \
             [q for q in qs if q.family == "multi_hop_dependency"][:5]
    result = metrics.abstention_prf(
        _by_id(sample, [_pred(abstained=True) for _ in sample]), sample)
    assert result["recall"] == 1.0
    assert result["precision"] == 0.5
    assert result["false_abstain_rate"] == 1.0


def test_precision_is_none_when_the_system_never_abstains(corpus, qs):
    """Perfect precision over zero abstentions describes a system that does not abstain, and
    the recall column already says that."""
    sample = [q for q in qs if q.family == "unanswerable"][:3]
    result = metrics.abstention_prf(_by_id(sample, [_pred() for _ in sample]), sample)
    assert result["precision"] is None and result["f1"] is None
    assert result["recall"] == 0.0


def test_the_two_unanswerable_modes_are_reported_separately(corpus, qs):
    """`nonexistent_entity` is the easy half; collapsing the modes hides the hard one."""
    unanswerable = [q for q in qs if q.family == "unanswerable"]
    plausible = [q for q in unanswerable if q.mode == "plausible_but_absent"][:4]
    nonexistent = [q for q in unanswerable if q.mode == "nonexistent_entity"][:4]
    sample = plausible + nonexistent
    preds = _by_id(
        sample,
        [_pred() for _ in plausible] + [_pred(abstained=True) for _ in nonexistent],
    )
    by_mode = metrics.abstention_prf(preds, sample)["by_mode"]
    assert by_mode["plausible_but_absent"]["recall"] == 0.0
    assert by_mode["nonexistent_entity"]["recall"] == 1.0
    assert set(by_mode) == set(questions.UNANSWERABLE_MODES)


def test_predictions_are_keyed_by_question_id_not_zipped(corpus, qs):
    """Two parallel lists mis-align the moment either is filtered, and every question still
    gets a prediction — just not its own."""
    sample = [q for q in qs if q.family == "unanswerable"][:2]
    with pytest.raises(KeyError):
        metrics.abstention_prf([_pred(abstained=True) for _ in sample], sample)


# ── the dispatcher ────────────────────────────────────────────────────────────────────────

def test_family_8_routes_to_abstention_rather_than_being_scored_here(corpus, qs):
    q = next(q for q in qs if q.family == "unanswerable")
    row = metrics.end_to_end(q, _pred(abstained=True), corpus)
    assert row["scored_by"] == "abstention_prf" and row["score"] is None


def test_abstaining_on_an_answerable_question_scores_zero_rather_than_being_excluded(corpus, qs):
    """Excluding it would let a system raise its average by refusing what it finds hard."""
    q = next(q for q in qs if q.family == "multi_hop_dependency")
    row = metrics.end_to_end(q, _pred(abstained=True), corpus)
    assert row["score"] == 0.0 and row["abstained"] is True


def test_passage_set_families_report_one_recall_number_for_both_columns(corpus, qs):
    """Families 1 and 2 are answered BY the passage set, so end-to-end recall and citation
    recall are the same number by construction — computed once, not twice."""
    q = next(q for q in qs if q.family == "procedure_lookup" and corpus.relevant_passages(q))
    gold = sorted(corpus.relevant_passages(q))
    row = metrics.end_to_end(q, _pred(cited=gold[:1]), corpus)
    assert row["recall"] == row["citation_recall"] == 1 / len(gold)


def test_a_judged_score_is_refused_before_it_can_reach_an_average(corpus, qs):
    """Pitfall 11. Family 7's prose column stays flagged and separate; the refusal is here
    because the next honest-looking line of aggregation code is what folds it in."""
    q = next(q for q in qs if q.family == "synthesis")
    pred = _pred(answer={}, cited=[]) | {"judged_score": 0.9}
    with pytest.raises(ValueError, match="pitfall 11"):
        metrics.end_to_end(q, pred, corpus)


def test_a_prediction_missing_its_citations_is_refused(corpus, qs):
    """Scoring it anyway would report a grounding failure the answerer never committed."""
    q = next(q for q in qs if q.family == "causal_recall")
    with pytest.raises(ValueError, match="cited_passage_ids"):
        metrics.end_to_end(q, {"answer": [], "abstained": False}, corpus)


def test_a_perfect_answerer_scores_one_on_every_answerable_family(corpus, qs):
    """The integration check: gold answer plus gold citations is a 1.0 in every family, and
    every family is actually exercised rather than the two that happen to come first."""
    seen = set()
    for q in qs:
        if questions.ANSWER_TYPE[q.family] == "abstain" or not corpus.relevant_passages(q):
            continue
        row = metrics.end_to_end(
            q, _pred(answer=q.gold_answer, cited=sorted(corpus.relevant_passages(q))), corpus)
        assert row["score"] == 1.0, (q.family, q.question_id, row)
        assert row["citation_recall"] == 1.0
        seen.add(q.family)
    assert seen == {f for f in questions.ALL_FAMILIES if questions.ANSWER_TYPE[f] != "abstain"}
