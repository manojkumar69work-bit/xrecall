"""Part 6's pair builder, tested where a wrong answer still trains a model and still reports a rate.

The expensive failures here are all silent. Pairs read off the retriever's order instead of the
teacher's would train the student to reproduce the bi-encoder and the loss curve would look fine.
A holdout split by pair, or by question within one team, would report near-perfect distillation
fidelity from a student that never read the query. A
gold filter slipped into the pair builder would improve every number in the report while quietly
turning a distilled reranker into a gold-supervised one. Each of those has a test below.

Nothing here needs a checkpoint, a GPU or a collected judgment: the judgments are synthetic dicts
in the shape `collect_judgments.judge_one` writes, and the corpus is a stub. That is the reason
this half of the file was written first.
"""

from __future__ import annotations

import pytest

from scripts.train_reranker import (
    MIN_REORDERING_WEIGHT_FRACTION,
    NDCG_K,
    JudgmentDrift,
    _bucket,
    build_pairs,
    holdout_split,
    holdout_teams,
    load_judgments,
    pairs_for,
    straddling,
    summarize,
    swap_weight,
    verdicts,
)
from xrecall_bench import metrics


# ── the weight ───────────────────────────────────────────────────────────────────────────────
def test_the_weight_is_the_metrics_discount_and_not_a_second_copy():
    """If this ever stops holding, the loss is optimising a discount the ablation table does not
    report — and both numbers would still look reasonable."""
    assert swap_weight(1, 4) == abs(metrics.discount(1, NDCG_K) - metrics.discount(4, NDCG_K))


def test_a_pair_entirely_below_the_cutoff_weighs_exactly_zero():
    """Not merely small. A swap at ranks 11 and 12 cannot move nDCG@10 by any amount."""
    assert swap_weight(NDCG_K + 1, NDCG_K + 2) == 0.0


def test_the_boundary_pair_outweighs_a_shallow_neighbour_pair():
    """Documented and deliberate: deciding what is inside the measured window matters more than
    ordering two passages that are both already inside it. Pinned so that a future edit which
    'fixes' the cliff has to argue with a test."""
    assert swap_weight(NDCG_K, NDCG_K + 1) > swap_weight(2, 3)


def test_the_weight_does_not_depend_on_which_argument_came_first():
    assert swap_weight(3, 9) == swap_weight(9, 3)


# ── the judgment file ────────────────────────────────────────────────────────────────────────
def _judgment(qid="q-1", ranked=("p1", "p2", "p3"), retrieved=None, **kw):
    record = {
        "question_id": qid,
        "family": "procedure_lookup",
        "method": "listwise",
        "ranked": list(ranked) if ranked is not None else None,
        "retrieved": list(retrieved if retrieved is not None else ranked or []),
        "presented": list(ranked or []),
        "echoed_retriever_order": False,
    }
    record.update(kw)
    return record


def _write(tmp_path, records):
    import json
    path = tmp_path / "judgments.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_a_malformed_judgment_is_counted_and_contributes_no_pairs(tmp_path):
    path = _write(tmp_path, [_judgment("q-1"), _judgment("q-2", ranked=None)])
    records, stats = load_judgments(path)
    assert [r["question_id"] for r in records] == ["q-1"]
    assert stats["malformed"] == 1 and stats["usable"] == 1


def test_a_duplicate_question_id_keeps_the_later_record_and_says_so(tmp_path):
    """Same resolution as `collect_judgments.read_done`: the output file is the resume state, so
    last-wins there has to mean last-wins here too."""
    path = _write(tmp_path, [_judgment("q-1", ranked=("p1", "p2", "p3")),
                             _judgment("q-1", ranked=("p3", "p2", "p1"))])
    records, stats = load_judgments(path)
    assert len(records) == 1
    assert records[0]["ranked"] == ["p3", "p2", "p1"]
    assert stats["duplicate_question_ids"] == 1


def test_a_later_malformed_record_retracts_an_earlier_good_one(tmp_path):
    """Last-wins has to apply to the malformed case too, or the two readers of this file disagree
    about which record is current."""
    path = _write(tmp_path, [_judgment("q-1"), _judgment("q-1", ranked=None)])
    records, _ = load_judgments(path)
    assert records == []


def test_pointwise_judgments_are_refused_rather_than_read_as_an_ordering(tmp_path):
    path = _write(tmp_path, [_judgment("q-1", method="pointwise")])
    with pytest.raises(ValueError, match="listwise"):
        load_judgments(path)


# ── the pairs ────────────────────────────────────────────────────────────────────────────────
class _P:
    def __init__(self, text):
        self.text = text


class _Q:
    def __init__(self, qid, text="why did the queue back up?"):
        self.question_id = qid
        self.family = "procedure_lookup"
        self.text = text
        self.entity_ids = ["payments-ledger-api"]


class _Corpus:
    """Enough corpus to build pairs: passage text and the one relevance function."""

    def __init__(self, texts, gold=()):
        self.passages = {pid: _P(text) for pid, text in texts.items()}
        self._gold = set(gold)

    def relevant_passages(self, question):
        return set(self._gold)


def _text_of(corpus):
    return lambda pid: corpus.passages[pid].text


def test_the_pairs_follow_the_teachers_order_and_not_the_retrievers():
    """The whole point of the collection. Reading `retrieved` here would train the student to
    reproduce the bi-encoder and every number in the report would still look plausible."""
    corpus = _Corpus({"p1": "one", "p2": "two"})
    record = _judgment(ranked=("p2", "p1"), retrieved=("p1", "p2"))
    pairs, _ = pairs_for(record, query="q", text_of=_text_of(corpus), gold=set())
    assert [(p.high, p.low) for p in pairs] == [("p2", "p1")]


def test_a_pair_the_retriever_had_the_other_way_round_is_flagged():
    corpus = _Corpus({"p1": "one", "p2": "two"})
    reordered = pairs_for(_judgment(ranked=("p2", "p1"), retrieved=("p1", "p2")),
                          query="q", text_of=_text_of(corpus), gold=set())[0]
    agreed = pairs_for(_judgment(ranked=("p1", "p2"), retrieved=("p1", "p2")),
                       query="q", text_of=_text_of(corpus), gold=set())[0]
    assert [p.reorders_retriever for p in reordered] == [True]
    assert [p.reorders_retriever for p in agreed] == [False]


def test_two_passages_with_identical_text_produce_no_pair():
    """This corpus restates boilerplate across sibling runbooks. Asking a cross-encoder to score
    the same string differently for the same query is unsatisfiable, not hard."""
    corpus = _Corpus({"p1": "drain the queue", "p2": "drain   the\nqueue "})
    pairs, drops = pairs_for(_judgment(ranked=("p1", "p2")), query="q",
                             text_of=_text_of(corpus), gold=set())
    assert pairs == []
    assert drops["identical_text"] == 1


def test_near_duplicate_text_still_produces_a_pair():
    """The near-duplicate family is the hardest thing the reranker does. A similarity threshold
    here would delete exactly the pairs worth training on."""
    corpus = _Corpus({"p1": "drain the checkout queue", "p2": "drain the payments queue"})
    pairs, drops = pairs_for(_judgment(ranked=("p1", "p2")), query="q",
                             text_of=_text_of(corpus), gold=set())
    assert len(pairs) == 1 and not drops


def test_a_pair_the_teacher_got_wrong_is_kept_and_flagged_not_filtered():
    """The load-bearing decision in this file. Filtering these would improve every number in the
    report and silently convert distillation into gold supervision."""
    corpus = _Corpus({"p1": "wrong but confident", "p2": "the actual answer"}, gold={"p2"})
    pairs, _ = pairs_for(_judgment(ranked=("p1", "p2")), query="q",
                         text_of=_text_of(corpus), gold={"p2"})
    assert len(pairs) == 1
    assert pairs[0].inverts_gold is True


def test_a_pair_the_teacher_got_right_is_not_flagged_as_an_inversion():
    corpus = _Corpus({"p1": "the actual answer", "p2": "not it"}, gold={"p1"})
    pairs, _ = pairs_for(_judgment(ranked=("p1", "p2")), query="q",
                         text_of=_text_of(corpus), gold={"p1"})
    assert pairs[0].inverts_gold is False


def test_a_depth_twenty_judgment_yields_the_documented_one_hundred_and_forty_five_pairs():
    """190 pairs minus the 45 that sit entirely below rank 10. The number is quoted in the module
    docstring, so it is pinned here rather than left to be re-derived by a reader."""
    ids = [f"p{i}" for i in range(20)]
    corpus = _Corpus({pid: f"text {pid}" for pid in ids})
    pairs, drops = pairs_for(_judgment(ranked=ids), query="q",
                             text_of=_text_of(corpus), gold=set())
    assert len(pairs) == 145
    assert drops["below_the_metric"] == 45


def test_a_judgment_for_a_question_this_corpus_does_not_generate_is_fatal():
    """A regenerated corpus renumbers question ids. Skipping the ones that no longer resolve would
    train on whatever fraction survived and report a query count that looked disappointing."""
    corpus = _Corpus({"p1": "one", "p2": "two"})
    with pytest.raises(JudgmentDrift, match="do not generate"):
        build_pairs([_judgment("q-9")], corpus, {"q-1": _Q("q-1")})


def test_a_judgment_ranking_a_passage_id_this_chunking_does_not_contain_is_fatal():
    corpus = _Corpus({"p1": "one"})
    with pytest.raises(JudgmentDrift, match="does not contain"):
        build_pairs([_judgment("q-1", ranked=("p1", "p404"))], corpus, {"q-1": _Q("q-1")})


def test_the_query_text_comes_from_the_question_and_not_the_judgment():
    """The judgment record stores ids, never the question text. If this regressed to a field on
    the record the pairs would train on empty strings."""
    corpus = _Corpus({"p1": "one", "p2": "two"})
    pairs, _ = build_pairs([_judgment("q-1", ranked=("p1", "p2"))], corpus,
                           {"q-1": _Q("q-1", text="how do I drain the queue?")})
    assert {p.query for p in pairs} == {"how do I drain the queue?"}


# ── the holdout ──────────────────────────────────────────────────────────────────────────────
TEAMS = ("payments", "checkout", "search", "identity", "media", "ledger", "inventory")


def _pairs_over(qids, *, reorders=False, teams_of=None):
    """One pair per question. `teams_of(qid)` names its teams; by default they cycle the train cohort."""
    corpus = _Corpus({"p1": "one", "p2": "two"})
    out = []
    for i, qid in enumerate(qids):
        record = _judgment(qid, ranked=("p1", "p2"),
                           retrieved=("p2", "p1") if reorders else ("p1", "p2"))
        teams = teams_of(qid) if teams_of else (TEAMS[i % len(TEAMS)],)
        out += pairs_for(record, query="q", text_of=_text_of(corpus), gold=set(), teams=teams)[0]
    return out


def test_no_team_appears_on_both_sides_of_the_holdout():
    """Holding out questions rather than teams let a student that memorised which passages the
    teacher likes, and ignored the query, score 0.77 fidelity while dev nDCG@10 fell to 0.087:
    held-out questions about the same services rank the same passages."""
    pairs = _pairs_over([f"q-{i}" for i in range(70)])
    train, holdout = holdout_split(pairs)
    assert {t for p in train for t in p.teams} & {t for p in holdout for t in p.teams} == set()
    assert {p.question_id for p in train} & {p.question_id for p in holdout} == set()
    assert holdout and train


def test_one_whole_team_is_held_out():
    pairs = _pairs_over([f"q-{i}" for i in range(70)])
    _, holdout = holdout_split(pairs)
    assert len(holdout_teams(pairs)) == 1
    assert {t for p in holdout for t in p.teams} == holdout_teams(pairs)
    assert len({p.question_id for p in holdout}) == 10


def test_a_question_naming_a_held_and_a_training_team_is_on_neither_side_and_counted():
    pairs = _pairs_over([f"q-{i}" for i in range(70)])
    (held,) = holdout_teams(pairs)
    other = next(t for t in TEAMS if t != held)
    pairs += _pairs_over(["q-both"], teams_of=lambda qid: tuple(sorted((held, other))))
    train, holdout = holdout_split(pairs)
    assert "q-both" not in {p.question_id for p in train + holdout}
    assert straddling(pairs) == 1


def test_a_question_naming_no_team_trains():
    pairs = _pairs_over([f"q-{i}" for i in range(70)])
    pairs += _pairs_over(["q-none"], teams_of=lambda qid: ())
    train, _ = holdout_split(pairs)
    assert "q-none" in {p.question_id for p in train}


def test_the_holdout_is_the_same_set_on_every_run():
    pairs = _pairs_over([f"q-{i}" for i in range(100)])
    first = {p.question_id for p in holdout_split(pairs)[1]}
    second = {p.question_id for p in holdout_split(pairs)[1]}
    assert first == second


def test_the_bucket_is_stable_across_processes():
    """Pinned to a literal on purpose: Python's own `hash` is salted per process, so a regression
    to it would pass the test above and still reshuffle the holdout between runs."""
    assert _bucket("q-1", 1) == pytest.approx(0.10201833162169457)


# ── the report and the gates ─────────────────────────────────────────────────────────────────
def _summary(pairs, records=None, load_stats=None):
    return summarize(records or [], pairs, load_stats or {"records": len(pairs), "usable": 1},
                     {"drops": {}, "depths": {}})


def test_the_weighted_and_unweighted_reordering_rates_are_both_reported():
    """With weights spanning 0.004 to 1.0 the two can differ by a lot, and quoting only the count
    would describe a training set the loss does not see."""
    corpus = _Corpus({f"p{i}": f"text {i}" for i in range(10)})
    ids = [f"p{i}" for i in range(10)]
    # The retriever agreed with the teacher everywhere except the top pair, which carries the
    # most weight of any adjacent pair in the list.
    record = _judgment(ranked=ids, retrieved=[ids[1], ids[0], *ids[2:]])
    pairs, _ = pairs_for(record, query="q", text_of=_text_of(corpus), gold=set())
    stats = _summary(pairs)["all"]
    assert stats["reordering"] < stats["reordering_weight_fraction"]


def test_a_teacher_that_agreed_with_the_retriever_fails_the_gate():
    """Not a training failure — a provable ceiling. The best student reproduces the bi-encoder, so
    `plus_rerank` is a flat ablation row before a single step is taken."""
    pairs = _pairs_over([f"q-{i}" for i in range(300)], reorders=False)
    stats = _summary(pairs)
    assert stats["all"]["reordering_weight_fraction"] == 0.0
    assert verdicts(stats)["pairs_reorder_the_retriever"] is False


def test_a_teacher_that_reordered_everything_passes_that_gate():
    pairs = _pairs_over([f"q-{i}" for i in range(300)], reorders=True)
    stats = _summary(pairs)
    assert stats["all"]["reordering_weight_fraction"] >= MIN_REORDERING_WEIGHT_FRACTION
    assert verdicts(stats)["pairs_reorder_the_retriever"] is True


def test_a_handful_of_queries_is_not_a_training_set():
    pairs = _pairs_over([f"q-{i}" for i in range(12)], reorders=True)
    assert verdicts(_summary(pairs))["enough_training_queries"] is False


def test_a_judgment_file_that_mostly_failed_to_parse_fails_the_gate():
    pairs = _pairs_over([f"q-{i}" for i in range(300)], reorders=True)
    stats = _summary(pairs, load_stats={"records": 400, "malformed": 100, "usable": 300})
    assert stats["malformed_rate"] == 0.25
    assert verdicts(stats)["judgments_mostly_parsed"] is False


def test_per_family_slices_are_reported_separately():
    """The average is for the abstract; the per-family table is the result (pitfall 9)."""
    corpus = _Corpus({"p1": "one", "p2": "two"})
    records = [_judgment("q-1", ranked=("p1", "p2")),
               _judgment("q-2", ranked=("p1", "p2"), family="temporal_change")]
    pairs = []
    for record in records:
        pairs += pairs_for(record, query="q", text_of=_text_of(corpus), gold=set())[0]
    families = _summary(pairs)["families"]
    assert set(families) == {"procedure_lookup", "temporal_change"}
    assert families["temporal_change"]["pairs"] == 1
