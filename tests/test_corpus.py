"""Corpus invariants: the near-duplicate trap, restatement, chunking, provenance.

Several of these duplicate assertions that `generate` already makes internally. That is
deliberate: the internal ones stop a bad corpus from ever being written, and these ones make the
requirement legible to someone reading the test suite to find out what the corpus is supposed to
be. If one of these fires without the internal one firing first, the internal check has drifted.
"""

from __future__ import annotations

from xrecall_bench import corpus as corpus_mod
from xrecall_bench.corpus import Unit, chunk_units

# ── the near-duplicate trap ───────────────────────────────────────────────────────────────

def test_procedures_fan_out_over_multiple_services(corpus):
    """Without near-identical siblings, off-the-shelf embeddings score ~0.9 and there is no
    project. Every procedure must exist for at least 3 services."""
    groups = _procedure_groups(corpus)
    assert groups
    for key, members in groups.items():
        assert len(members) >= corpus_mod.NEAR_DUPLICATE_FANOUT[0], f"{key} fans out to {members}"


def _procedure_groups(corpus) -> dict[str, list[str]]:
    """`{procedure_key: [service, ...]}` — the near-duplicate sibling sets.

    Keyed on `procedure_key`, never on (slug, variant): there are more procedures than
    (archetype, variant) pairs, so that pair repeats across cohorts and grouping on it silently
    merges two unrelated procedures.
    """
    groups: dict[str, list[str]] = {}
    for fact in corpus.facts.values():
        if fact.kind == "procedure":
            groups.setdefault(fact.value["procedure_key"], []).append(fact.subject)
    return groups


def test_sibling_runbooks_disagree_on_every_answer(corpus):
    """The disambiguation question must have exactly one correct answer.

    Two siblings sharing a threshold would make family 2 score coin flips as successes — and the
    family would look like it was measuring disambiguation the whole time.
    """
    for kind in ("threshold", "escalation_target"):
        groups: dict[str, list] = {}
        for fact in corpus.facts.values():
            if fact.kind != kind:
                continue
            groups.setdefault(fact.fact_id.split(":")[1], []).append(fact.value)
        assert groups
        for key, values in groups.items():
            assert len(set(map(str, values))) == len(values), f"{kind} {key} repeats: {values}"


def test_sibling_runbooks_are_lexically_near_identical(corpus):
    """The trap only works if the siblings really are near-duplicates. Measured, not assumed.

    Token Jaccard over the procedure's step passages must be high — if a template change made
    siblings diverge, family 2 quietly becomes a second `procedure_lookup`.
    """
    import re

    by_group: dict[str, list[str]] = {}
    for fact in corpus.facts.values():
        if fact.kind == "procedure":
            text = " ".join(corpus.passages[p].text for p in fact.passage_ids)
            by_group.setdefault(fact.value["procedure_key"], []).append(text)

    similarities = []
    for texts in by_group.values():
        for i in range(len(texts) - 1):
            a = set(re.findall(r"[a-z]{3,}", texts[i].lower()))
            b = set(re.findall(r"[a-z]{3,}", texts[i + 1].lower()))
            similarities.append(len(a & b) / len(a | b))
    assert similarities
    mean = sum(similarities) / len(similarities)
    assert mean > 0.7, f"sibling runbooks are only {mean:.2f} similar — the trap is not set"


def test_fanout_stays_inside_one_cohort(corpus):
    """Siblings straddling train and test would make the hard negatives mined for a train question
    be test-cohort passages — so the encoder would train on test entity names while every
    disjointness assertion still passed."""
    for key, members in _procedure_groups(corpus).items():
        splits = {corpus.catalog.split_of(m) for m in members}
        assert len(splits) == 1, f"{key} fans out across {splits}"


# ── restatement, in both directions ───────────────────────────────────────────────────────

def test_facts_are_restated_across_stores(corpus):
    """Fact-level relevance is only necessary if facts really are restated in different documents.
    This is the premise of `scripts/attack_relevance.py`; if it fails, the attack's finding is an
    artifact."""
    threshold = [f for f in corpus.facts.values() if f.kind == "threshold"]
    cross_store = [
        f for f in threshold
        if len({corpus.passages[p].store for p in f.passage_ids}) > 1
    ]
    assert len(cross_store) / len(threshold) > 0.5, (
        f"only {len(cross_store)}/{len(threshold)} threshold facts appear in more than one store"
    )


def test_no_fact_is_restated_so_often_that_recall_is_free(corpus):
    """The mirror image of pitfall 2. A fact in twelve passages makes recall@20 trivial and the
    family stops discriminating in the other direction."""
    worst = max((len(f.passage_ids), f.fact_id) for f in corpus.facts.values())
    assert worst[0] <= 8, f"{worst[1]} appears in {worst[0]} passages"


def test_every_fact_has_provenance(corpus):
    """A fact with no passage is a gold label pointing at nothing, and it drags its family's recall
    toward zero in a way that reads exactly like a bad retriever."""
    orphans = [f.fact_id for f in corpus.facts.values() if not f.passage_ids]
    assert orphans == []


def test_no_passage_states_a_fact_it_is_not_labelled_with(corpus):
    """A generator-manufactured false negative: the worst kind of label noise, because it is
    invisible and it penalises precisely the retriever that worked.

    Checked on threshold facts, where the value is a bare number that can be searched for in the
    text. A passage naming service S and the threshold value of one of S's procedures must be in
    that fact's gold set.
    """
    by_service: dict[str, list] = {}
    for fact in corpus.facts.values():
        if fact.kind == "threshold":
            by_service.setdefault(fact.subject, []).append(fact)

    unlabelled = []
    for pid, passage in corpus.passages.items():
        if passage.store not in ("runbooks", "postmortems", "alerts", "threads"):
            continue
        for sid in passage.entity_ids:
            for fact in by_service.get(sid, []):
                token = str(fact.value)
                if f" {token}" in passage.text and pid not in fact.passage_ids:
                    unlabelled.append((pid, fact.fact_id, token))
    # A bare number can coincide by chance (a timestamp, a row count), so this is a rate check
    # rather than an absolute one — but the rate must stay low or the labels are noise.
    rate = len(unlabelled) / max(1, len(corpus.passages))
    assert rate < 0.02, f"{len(unlabelled)} passages state a threshold they are not labelled with"


# ── chunking ──────────────────────────────────────────────────────────────────────────────

def _units(*specs) -> list[Unit]:
    return [
        Unit(unit_id=f"d#u{i}", doc_id="d", store="runbooks", text=text, kind=kind,
             heading_path=head)
        for i, (text, kind, head) in enumerate(specs)
    ]


def test_chunking_never_splits_a_unit():
    """The Part 2 structural rule. A chunk ending mid-command at `sudo systemctl restart` retrieves
    for nothing; one carrying the whole command is an asset."""
    long_step = "3. " + "sudo systemctl restart the-thing && check-output " * 40
    units = _units(("1. short", "step", ("T", "P")), (long_step, "step", ("T", "P")))
    passages = chunk_units(units, size=64, structure_aware=True)
    texts = [p.text for p in passages]
    assert any(long_step in t for t in texts), "an oversized unit was split"
    assert sum(len(p.unit_ids) for p in passages) == 2


def test_oversized_unit_overflows_rather_than_truncating():
    units = _units(("x" * 5000, "step", ("T", "P")))
    passages = chunk_units(units, size=32, structure_aware=True)
    assert len(passages) == 1
    assert len(passages[0].text) == 5000


def test_atomic_kinds_are_never_merged():
    """Changelog entries and action items must be one passage each: family 4 and family 7 answer
    with their ids, and a merged passage would give credit for ids the retriever never found."""
    units = [
        Unit(unit_id=f"d#u{i}", doc_id="d", store="changelog", text=f"- CHG-{i} tiny", kind="entry",
             heading_path=("Log",))
        for i in range(12)
    ]
    passages = chunk_units(units, size=1024, structure_aware=True)
    assert len(passages) == 12
    assert all(len(p.unit_ids) == 1 for p in passages)


def test_non_atomic_units_do_merge_when_the_budget_allows():
    """Structure-aware means "only split at a boundary", not "one passage per heading". Refusing to
    merge two small adjacent sections would make passage count a function of heading density
    rather than of chunk size, and the sweep would be measuring the wrong thing."""
    units = _units(
        ("intro text", "section", ("T",)),
        ("1. one", "step", ("T", "P")),
        ("2. two", "step", ("T", "P")),
    )
    assert len(chunk_units(units, size=512, structure_aware=True)) == 1


def test_every_unit_lands_in_exactly_one_passage(corpus):
    """With overlap disabled. A unit in no passage is unretrievable text carrying real facts; a
    unit in two would double-count it in the gold set."""
    assert corpus.chunking.get("overlap", 0.0) == 0.0
    for unit_id in corpus.units:
        assert len(corpus.unit_to_passages.get(unit_id, [])) == 1, unit_id


def test_passages_stay_inside_the_token_budget(corpus):
    """Approximate — the real tokenizer check is `Index._assert_no_truncation` (pitfall 4). This
    catches a chunker that ignores its budget entirely, which the tokenizer check would report as
    a model problem."""
    budget_chars = corpus.chunking["size"] * corpus_mod.CHARS_PER_TOKEN
    oversized = [
        p.passage_id for p in corpus.passages.values()
        if len(p.text) > budget_chars and len(p.unit_ids) > 1
    ]
    assert oversized == [], f"{len(oversized)} multi-unit passages exceed the budget"


# ── policies ──────────────────────────────────────────────────────────────────────────────

def test_policy_clauses_are_split_and_numbered(corpus):
    """Families 3 and 6 cite clauses by number. A parser that merged two clauses would move those
    citations onto the wrong text, silently."""
    clauses = [f for f in corpus.facts.values() if f.kind == "policy_clause"]
    assert len(clauses) >= 18
    for doc in ("change_management", "alerting", "paging", "capacity"):
        numbers = sorted(
            f.value["clause"] for f in clauses if f.value["document"] == doc
        )
        assert numbers == list(range(1, len(numbers) + 1)), f"{doc} clauses are {numbers}"
    cm4 = corpus.facts["policy:change_management:4"]
    text = " ".join(corpus.passages[p].text for p in cm4.passage_ids)
    assert "tier-1" in text and "downstream" in text
