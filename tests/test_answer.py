"""The extractive answerer: routing, extraction, abstention, and the shared serializer.

The claim this file defends is that the end-to-end column measures RETRIEVAL. That only holds
if extraction is exact when the right passages are in front of it — so the centre of this file
is the oracle check: hand each family its gold passages and require the gold answer back. A
family that cannot reach 1.0 on oracle retrieval has an extractor bug, and every ablation row
beneath it would have been reporting that bug as a retriever difference.

The other half is the traps the corpus was built to set: the sibling runbook with a different
number, the expired freeze that still carries an exception ticket, the two traversal directions
that answer each other's questions.
"""

from __future__ import annotations

import json

import pytest

from retrieval import answer as A
from xrecall_bench import metrics, questions


def _gold(corpus, q):
    return sorted(corpus.relevant_passages(q))


def _one(qs, family, **attrs):
    return next(q for q in qs if q.family == family
                and all(getattr(q, k) == v for k, v in attrs.items()))


# ── routing ───────────────────────────────────────────────────────────────────────────────

def test_the_router_never_sees_the_family_and_still_agrees_with_it(qs):
    """If this needed `question.family` it would be reading the generator's mind, and family 8
    would be detectable by construction."""
    accuracy = A.route_accuracy(qs)
    assert accuracy["overall"] == 1.0
    assert set(accuracy["by_family"]) == {
        f for f in questions.ALL_FAMILIES if metrics.ANSWER_TYPE[f] != "abstain"}


def test_unanswerable_questions_route_to_a_real_answer_type(qs):
    """Family 8 mimics other families' phrasings ON PURPOSE. Routing them to "abstain" would
    make the abstention column a measurement of the generator's templates."""
    absent = _one(qs, "unanswerable", mode="plausible_but_absent")
    assert A.route(absent.text) == "scalar_threshold"


# ── the oracle check ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("family", [
    f for f in questions.ALL_FAMILIES if metrics.ANSWER_TYPE[f] != "abstain"])
def test_extraction_is_exact_when_the_gold_passages_are_retrieved(corpus, qs, family):
    """The end-to-end column is a retrieval measurement. That is only true if extraction stops
    being the bottleneck once the right passages arrive."""
    sample = [q for q in qs if q.family == family][:25]
    scores = []
    for q in sample:
        pred = A.answer(q.text, _gold(corpus, q), corpus)
        scores.append(metrics.end_to_end(q, pred, corpus)["score"] or 0.0)
    assert sum(scores) / len(scores) >= 0.99, f"{family}: {sum(scores) / len(scores):.3f}"


# ── the traps ─────────────────────────────────────────────────────────────────────────────

def test_the_sibling_runbook_does_not_answer_this_services_question(corpus, qs):
    """Family 2 in one assertion: the same procedure exists for several services with the same
    wording and a different number. Reading the field without checking the service is the
    failure the family was built to catch, so the sibling is ranked FIRST here."""
    q = _one(qs, "near_duplicate")
    gold = _gold(corpus, q)
    sibling = next(
        pid for pid, p in corpus.passages.items()
        if p.store == "runbooks" and pid not in gold
        and (A.ESCALATION_FIELD.search(p.text) or A.THRESHOLD_FIELD.search(p.text))
    )
    pred = A.answer(q.text, [sibling, *gold], corpus)
    assert pred["answer"] == q.gold_answer


def test_the_two_traversal_directions_do_not_answer_each_others_questions(corpus, qs):
    """Pitfall 12. A system with these backwards is plausible, stable and wrong in both
    directions at once, which is why both variants are generated."""
    blast = _one(qs, "multi_hop_dependency")
    service = A.Q_BLAST_RADIUS.search(blast.text).group("service")
    upstream = next(
        q for q in qs if q.family == "multi_hop_dependency"
        and (m := A.Q_UPSTREAM.search(q.text)) and m.group("service") == service)
    everything = sorted(set(_gold(corpus, blast)) | set(_gold(corpus, upstream)))
    down = A.answer(blast.text, everything, corpus)["answer"]
    up = A.answer(upstream.text, everything, corpus)["answer"]
    assert down != up
    assert set(down) == set(blast.gold_answer) and set(up) == set(upstream.gold_answer)


def test_an_expired_freeze_permits_the_deploy_even_with_an_exception_ticket(corpus, qs):
    """The answer cannot be read off the presence of an "EXC-" string: an expired freeze
    permits regardless of its ticket, and an active one without a ticket refuses."""
    def freeze_passages(state_suffix):
        return [pid for pid in corpus.passages if pid.startswith("frz-")
                and pid.split("#")[0].endswith(state_suffix)]

    for q in [q for q in qs if q.family == "policy_constraint"][:40]:
        service = A.Q_POLICY.search(q.text).group("service")
        for pid in freeze_passages("-expired") + freeze_passages("-active"):
            text = corpus.passages[pid].text
            scope = A.FREEZE_SCOPE.search(text)
            if not scope or service not in scope.group(2):
                continue
            window = A.FREEZE_WINDOW.search(text)
            active = window.group(1) <= corpus.frozen_now <= window.group(2)
            has_exception = A.FREEZE_EXCEPTION.search(text) is not None
            verdict = A.answer(q.text, [pid], corpus)["answer"]
            assert verdict == ((not active) or has_exception), (pid, q.text)
        return  # one service is enough; every freeze covering it was checked


def test_the_temporal_window_excludes_the_opening_incidents_own_day(corpus, qs):
    """"Between the two incidents" — a change on the opening day is before the interval and one
    on the closing day is inside it. Family 7 uses the opposite convention; see the extractor."""
    q = _one(qs, "temporal_change")
    match = A.Q_TEMPORAL.search(q.text)
    start = A._pretty_to_iso(match.group("start"))
    service = match.group("service")
    dates = [
        when for pid in corpus.passages
        for when, _cid, subject in A.CHANGE_LINE.findall(corpus.passages[pid].text)
        if subject == service
    ]
    assert any(d <= start for d in dates), "no change on or before the opening day to exclude"
    answered = A.answer(q.text, sorted(corpus.passages), corpus)["answer"]
    assert set(answered) == set(q.gold_answer)


def test_action_items_are_date_filtered_only_where_the_incident_date_was_retrieved(corpus, qs):
    """The limitation that decomposition is supposed to close, asserted rather than described:
    the date lives in the incident header, a different passage."""
    q = _one(qs, "synthesis")
    gold = _gold(corpus, q)
    items, _cited, unfiltered = A._extract_action_items(q.text, gold, corpus)
    assert unfiltered == len(items), "no incident header in the gold set, so nothing is filtered"
    headers = [pid for pid, p in corpus.passages.items()
               if A.INCIDENT_DATE.search(p.text) and any(
                   inc in p.text for inc in {m[2] for m in A.ACTION_ITEM.findall(
                       " ".join(corpus.passages[g].text for g in gold))})]
    _items2, _c2, unfiltered2 = A._extract_action_items(q.text, gold + headers, corpus)
    assert unfiltered2 < unfiltered


# ── citations and the extraction invariant ────────────────────────────────────────────────

def test_a_passage_set_answer_cites_at_most_the_budget(corpus, qs):
    """Without a budget, citing all 20 retrieved passages would score recall 1.0 for free and
    families 1 and 2 would be measuring k."""
    q = _one(qs, "procedure_lookup")
    pred = A.answer(q.text, sorted(corpus.passages)[:50], corpus)
    assert len(pred["cited_passage_ids"]) <= A.CITATION_BUDGET


def test_every_extracted_value_is_present_in_a_cited_passage(corpus, qs):
    """An extractor cannot hallucinate, but it can cite the wrong passage for a real value —
    which would inflate citation precision while looking grounded."""
    for q in [q for q in qs if q.family in ("temporal_change", "causal_recall")][:20]:
        pred = A.answer(q.text, _gold(corpus, q), corpus)
        assert A._verify_extraction(pred["answer"], pred["cited_passage_ids"], corpus)


def test_the_invariant_fires_when_citations_and_extraction_come_apart(corpus):
    assert not A._verify_extraction(["CHG-99999"], list(corpus.passages)[:3], corpus)


# ── abstention ────────────────────────────────────────────────────────────────────────────

def test_an_untuned_threshold_abstains_on_nothing_by_evidence(corpus, qs):
    """`ABSTAIN_THRESHOLD` is None until the dev sweep has run (pitfall 13). That is the
    absence of a policy, not a policy of never abstaining."""
    assert A.ABSTAIN_THRESHOLD is None
    q = _one(qs, "unanswerable", mode="nonexistent_entity")
    assert A.should_abstain(q.text, sorted(corpus.passages)[:20], None, corpus=corpus) is False


def test_an_empty_extraction_abstains_without_any_threshold(corpus, qs):
    q = _one(qs, "temporal_change")
    pred = A.answer(q.text, [], corpus)
    assert pred["abstained"] and pred["abstained_on"] == "no_extraction"


def test_an_invented_service_scores_less_evidence_than_a_real_one(corpus, qs):
    """The easy half of family 8, and the reason the score is IDF-weighted: a name that appears
    nowhere has to outweigh the common words around it."""
    fake = _one(qs, "unanswerable", mode="nonexistent_entity")
    real = _one(qs, "procedure_lookup")
    pool = sorted(corpus.passages)
    assert A.evidence_score(fake.text, pool, corpus) < A.evidence_score(real.text, pool, corpus)


def test_the_threshold_sweep_reports_the_curve_and_its_false_abstain_cost(corpus, qs):
    sample = [q for q in qs if q.family == "unanswerable"][:10] + \
             [q for q in qs if q.family == "procedure_lookup"][:10]
    evidence = {q.question_id: (0.0 if q.family == "unanswerable" else 1.0) for q in sample}
    out = A.tune_abstention(sample, evidence, grid=(0.0, 0.5, 1.0))
    assert [r["threshold"] for r in out["sweep"]] == [0.0, 0.5, 1.0]
    assert all("false_abstain_rate" in r for r in out["sweep"])
    assert out["best"]["threshold"] == 0.5 and out["best"]["f1"] == 1.0


# ── the serializer (Part 10) ──────────────────────────────────────────────────────────────

def test_the_xworld_style_is_the_envelope_the_student_was_cloned_on(corpus):
    """`{"rows": [...], "count": n, "truncated": bool}` — `xworld_env/tools.py:_truncate`."""
    pool = sorted(corpus.passages)[:15]
    payload = json.loads(A.serialize_results(pool, style="xworld_v1", corpus=corpus))
    assert set(payload) == {"rows", "count", "truncated"}
    assert payload["count"] == A.XWORLD_MAX_ROWS and payload["truncated"] is True


def test_both_styles_carry_the_same_passages_in_the_same_order(corpus):
    """The Part 10 controls isolate FORMAT from CONTENT. If the styles also differed in which
    passages they showed, neither control would isolate anything."""
    pool = sorted(corpus.passages)[:8]
    rows = json.loads(A.serialize_results(pool, style="xworld_v1", corpus=corpus))["rows"]
    text = A.serialize_results(pool, style="xrecall_v1", corpus=corpus)
    assert [r["id"] for r in rows] == pool
    assert [line.split(" — ")[0].split()[-1] for line in text.split("\n\n")] == pool


def test_an_unknown_style_is_refused_rather_than_defaulted(corpus):
    with pytest.raises(ValueError, match="unknown style"):
        A.serialize_results([], style="v2", corpus=corpus)


def test_evidence_reads_the_parsed_slots_not_the_template_words():
    q = "What number does the runbook for how to get more disk space on notify-api page at?"
    assert A._slots(q) == "how to get more disk space notify-api"


def test_date_slots_are_not_evidence():
    q = ("List every action item raised by notify-api incidents between 12 May 2025 and "
         "10 August 2025, and say which of them are still open.")
    assert A._slots(q) == "notify-api"


def test_an_unrouted_question_is_its_own_slot():
    q = "Which team owns notify-relay, and what tier is it?"
    assert A._slots(q) == q
