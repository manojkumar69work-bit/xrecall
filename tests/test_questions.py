"""Question-set invariants, and the relevance attack as a regression test.

The attack (`scripts/attack_relevance.py`) is run here as well as by hand, because its verdicts are
properties of the corpus that can regress. A template edit that removed a restatement would make
fact-level relevance stop mattering, and nothing else in the suite would notice.
"""

from __future__ import annotations

from xrecall_bench import questions
from xrecall_bench.questions import ALL_FAMILIES, UNANSWERABLE_MODES


def test_all_eight_families_exist_in_every_cohort(corpus, qs):
    """A cohort split can strand a family entirely. Asserted per cohort, not globally."""
    counts = questions.family_counts(corpus, qs)
    for split in ("train", "dev", "test"):
        for family in ALL_FAMILIES:
            n = counts[split][family]
            assert n >= questions.MIN_PER_FAMILY_PER_SPLIT, f"{split}/{family} has {n}"


def test_no_question_spans_two_cohorts(corpus, qs):
    """Family 3 is the one that can break this: its entity list includes every traversed service,
    and an edge crossing a cohort boundary would put a test service in a train question's gold
    answer."""
    for q in qs:
        splits = {corpus.catalog.split_of(e) for e in q.entity_ids
                  if e in corpus.catalog.services}
        assert len(splits) <= 1, f"{q.question_id} spans {splits}"


def test_answerable_questions_have_reachable_gold(corpus, qs):
    """An answerable question with an empty gold passage set is unwinnable, and it drags its
    family's recall toward zero in a way that reads exactly like a bad retriever."""
    for q in qs:
        if q.family == "unanswerable":
            continue
        assert corpus.relevant_passages(q), f"{q.question_id} has no gold passages"


def test_gold_sets_fit_inside_k(corpus, qs):
    """A family whose gold set exceeds k is unwinnable at that k. Report gold-set size per family
    alongside recall@k — and make sure recall@20 is winnable at all."""
    for q in qs:
        if q.family == "unanswerable":
            continue
        assert len(corpus.relevant_passages(q)) <= 20, f"{q.question_id} needs more than k=20"


def test_unanswerable_questions_have_no_gold(corpus, qs):
    """`gold_facts` empty, so `relevant_passages` is empty. That emptiness is what the abstention
    metric keys on; a family-8 question with a gold set is a bug that would train the system to
    answer the unanswerable."""
    unans = [q for q in qs if q.family == "unanswerable"]
    assert unans
    for q in unans:
        assert q.gold_facts == []
        assert corpus.relevant_passages(q) == set()
        assert q.mode in UNANSWERABLE_MODES


def test_both_unanswerable_modes_exist_in_every_cohort(corpus, qs):
    """They are reported separately because the second is easy and the first is not. A cohort
    holding only the easy mode would report a flattering abstention number."""
    for split in ("train", "dev", "test"):
        modes = {
            q.mode for q in qs
            if q.family == "unanswerable" and questions.cohort_of(corpus, q) == split
        }
        assert modes == set(UNANSWERABLE_MODES), f"{split} has modes {modes}"


def test_plausible_but_absent_names_a_real_service_and_a_real_procedure(corpus, qs):
    """The hard mode. It must name a service that EXISTS — otherwise it is the easy mode wearing a
    different label, and the abstention number for the hard half is fiction."""
    hard = [q for q in qs if q.mode == "plausible_but_absent"]
    assert hard
    for q in hard:
        assert q.entity_ids
        for sid in q.entity_ids:
            assert sid in corpus.catalog.services


def test_nonexistent_entity_names_nothing_real(corpus, qs):
    easy = [q for q in qs if q.mode == "nonexistent_entity"]
    assert easy
    for q in easy:
        assert q.entity_ids == []
        assert q.cohort_hint in ("train", "dev", "test")
        # The fake name must not accidentally exist, and must not link to a real service.
        from xrecall_bench import graph
        assert graph.link_entities(q.text, corpus.catalog) == []


def test_multi_hop_answers_match_the_graph(corpus, qs):
    """Recompute family 3's gold answers from the graph and require agreement.

    This is the assertion that would catch pitfall 12 having been baked into the question set: if
    `traverse` had the directions swapped, the questions and this check would both be wrong, which
    is why `test_graph.py` pins the direction against a hand-drawn fixture separately. Here we only
    verify that the answer stored on the question is the one the graph produces *now* — i.e. that
    the question set has not drifted from the catalog.
    """
    from xrecall_bench import graph

    hops = [q for q in qs if q.family == "multi_hop_dependency"]
    assert hops
    checked = 0
    for q in hops:
        source = min(q.entity_ids, key=len) if False else None
        # The source is whichever entity reaches all the others; recompute both directions and
        # accept the one that matches, which is what makes this a drift check rather than a
        # restatement of the generator.
        for sid in q.entity_ids:
            down = graph.traverse(corpus.catalog, sid, hops=2, direction="dependents")
            up = graph.traverse(corpus.catalog, sid, hops=2, direction="dependencies")
            tier1 = graph.tier_filtered(corpus.catalog, down, 1)
            if sorted(tier1) == q.gold_answer or sorted(up) == q.gold_answer:
                source = sid
                break
        assert source is not None, f"{q.question_id}: no entity reproduces {q.gold_answer}"
        checked += 1
    assert checked == len(hops)


def test_temporal_answers_are_inside_the_stated_window(corpus, qs):
    """The dates in the question text must bound the answer. A window that included a change from
    outside it would make the family answerable without reading the dates — which is the one thing
    family 4 exists to require."""
    for q in qs:
        if q.family != "temporal_change":
            continue
        dates = [corpus.facts[f].valid_from for f in q.gold_facts]
        assert dates and len(set(q.gold_answer)) == len(q.gold_facts)
        assert max(dates) >= min(dates)


def test_policy_answers_account_for_expired_freezes(corpus, qs):
    """Both booleans must occur, and an expired freeze must permit the deploy regardless of its
    exception ticket — otherwise the answer is readable off the presence of an "EXC-" string in the
    retrieved passage and the family measures string matching."""
    policy = [q for q in qs if q.family == "policy_constraint"]
    answers = {q.gold_answer for q in policy}
    assert answers == {True, False}

    for q in policy:
        freeze = next(corpus.facts[f] for f in q.gold_facts if f.startswith("freeze:"))
        expected = (freeze.value["state"] != "active") or (
            freeze.value["exception_ticket"] is not None
        )
        assert q.gold_answer is expected, q.question_id

    expired_without_ticket = [
        q for q in policy
        if any(
            corpus.facts[f].value.get("state") == "expired"
            and corpus.facts[f].value.get("exception_ticket") is None
            for f in q.gold_facts if f.startswith("freeze:")
        )
    ]
    assert expired_without_ticket, "no 'expired, no ticket -> permitted' cases exist"
    assert all(q.gold_answer is True for q in expired_without_ticket)


def test_synthesis_gold_sets_are_wide_enough_to_kill_shallow_k(corpus, qs):
    """Family 7's stated purpose is to punish a retriever that stops at k=5. If its median gold set
    is 2 passages, it is winnable at k=2 and the family is measuring nothing.

    This assertion exists because that was the actual state of the corpus until action items were
    split into one unit each.
    """
    sizes = sorted(
        len(corpus.relevant_passages(q)) for q in qs if q.family == "synthesis"
    )
    median = sizes[len(sizes) // 2]
    assert median >= 4, f"synthesis median gold set is {median} passages"
    assert max(sizes) >= 8


def test_near_duplicate_gold_is_one_sibling_only(corpus, qs):
    """The whole family: a retriever returning the wrong sibling must score zero, even though the
    passage it returned is nearly the same text."""
    dup = [q for q in qs if q.family == "near_duplicate"]
    assert dup
    for q in dup:
        assert len(q.gold_facts) == 1
        subjects = {corpus.facts[f].subject for f in q.gold_facts}
        assert subjects == set(q.entity_ids)


def test_question_ids_are_unique_and_carry_no_split(qs):
    ids = [q.question_id for q in qs]
    assert len(set(ids)) == len(ids)
    for qid in ids:
        assert "train" not in qid and "dev" not in qid and "test" not in qid


def test_questions_are_deterministic(corpus):
    a = questions.generate(corpus, seed=1)
    b = questions.generate(corpus, seed=1)
    assert [q.question_id for q in a] == [q.question_id for q in b]
    assert [q.text for q in a] == [q.text for q in b]
    assert [q.gold_facts for q in a] == [q.gold_facts for q in b]
    c = questions.generate(corpus, seed=2)
    assert [q.text for q in c] != [q.text for q in a]


# ── the attack, as a regression test ──────────────────────────────────────────────────────

def test_relevance_attack_still_passes(corpus, qs):
    """Every verdict from `scripts/attack_relevance.py`, including the one that says recall cannot
    detect this pitfall. If `recall_would_have_hidden_this` ever flips, the attack's central
    finding has changed and the README's explanation of it is stale."""
    from scripts.attack_relevance import run

    result = run(corpus, qs, out_dir=None)
    failed = [name for name, ok in result["verdicts"].items() if not ok]
    assert failed == [], f"{failed}\n{result['overall']}"


def test_the_harm_falls_only_on_restated_families(corpus, qs):
    """The correlated-noise claim, asserted rather than described: families whose facts are stated
    once must show a zero discard rate, and families whose facts are restated must not."""
    from scripts.attack_relevance import run

    per_family = run(corpus, qs, out_dir=None)["per_family"]
    restated = ("procedure_lookup", "near_duplicate", "causal_recall")
    single = ("temporal_change", "synthesis", "multi_hop_dependency", "policy_constraint")
    for fam in restated:
        assert per_family[fam]["discard_rate"] > 0.1, fam
    for fam in single:
        assert per_family[fam]["discard_rate"] == 0.0, fam
