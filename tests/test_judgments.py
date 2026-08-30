"""Part 6's collector, tested where it could silently produce a plausible number.

Every test here covers a path whose failure still writes a file and still prints a rate. The
collector spends money and its output gates the reranker, so the expensive failures are the quiet
ones: a rate computed over the wrong denominator, a permutation that drifts between runs, a
malformed reply patched into a judgment, a resume that re-bills what it already bought.

Nothing here touches the network. `ScriptedModel` replays fixed replies and a stub index replays
fixed rankings, which is what makes the parser's refusal paths testable at all — they are
exercised by replies a live provider would only produce occasionally.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from distill.models import FatalProviderError, Reply, ScriptedModel
from scripts.collect_judgments import (
    MAX_DISAGREEMENT,
    MalformedOrdering,
    collect,
    disagreement,
    judge_one,
    parse_ordering,
    presentation_order,
    read_done,
    summarize,
    verdicts,
)


# ── the parser ───────────────────────────────────────────────────────────────────────────────
def test_a_clean_ordering_becomes_zero_based_indices():
    assert parse_ordering("3,1,2", 3) == [2, 0, 1]


@pytest.mark.parametrize("text", [
    "[3] [1] [2]",
    "3\n1\n2\n",
    "Here is my ranking: 3, 1, 2.",
    "  3 , 1 , 2  ",
])
def test_the_formats_a_model_actually_returns_all_parse(text):
    """Brackets, newlines, a sentence of preamble. Refusing these would throw away judgments that
    are perfectly well-formed rankings wearing different punctuation."""
    assert parse_ordering(text, 3) == [2, 0, 1]


def test_a_repeated_label_is_refused_rather_than_deduplicated():
    """Dropping the duplicate would leave 2 of 3 passages ranked and a gap to fill. Whatever
    filled it would be a judgment the teacher never made."""
    with pytest.raises(MalformedOrdering, match="repeated"):
        parse_ordering("1,1,2", 3)


def test_a_label_outside_the_offered_range_is_refused():
    with pytest.raises(MalformedOrdering):
        parse_ordering("1,2,9", 3)


def test_a_short_ordering_is_refused_rather_than_padded():
    with pytest.raises(MalformedOrdering, match="expected 3"):
        parse_ordering("1,2", 3)


def test_prose_with_no_labels_is_refused():
    with pytest.raises(MalformedOrdering):
        parse_ordering("I cannot rank these passages.", 3)


# ── the presentation shuffle ──────────────────────────────────────────────────────────────────
def test_the_presentation_order_is_a_permutation():
    assert sorted(presentation_order("q-1", 20)) == list(range(20))


def test_the_same_question_is_always_presented_the_same_way():
    """Seeded from the question id, so resume and --pilot show a query the permutation it had
    the first time. Otherwise two runs' judgments on one query are not comparable."""
    assert presentation_order("q-1", 20) == presentation_order("q-1", 20)


def test_different_questions_get_different_orders():
    orders = {tuple(presentation_order(f"q-{i}", 20)) for i in range(20)}
    assert len(orders) > 1


def test_the_shuffle_actually_shuffles():
    """A permutation that happened to be the identity would silently restore the echo bias the
    shuffle exists to break."""
    assert presentation_order("q-1", 20) != list(range(20))


# ── the agreement arithmetic ──────────────────────────────────────────────────────────────────
def test_a_perfect_ordering_inverts_nothing():
    inverted, comparable = disagreement(["a", "b", "c", "d"], {"a", "b"})
    assert (inverted, comparable) == (0, 4)


def test_a_reversed_ordering_inverts_every_pair():
    inverted, comparable = disagreement(["c", "d", "a", "b"], {"a", "b"})
    assert (inverted, comparable) == (4, 4)


def test_one_gold_pushed_below_one_nongold_counts_one_inversion():
    inverted, comparable = disagreement(["a", "c", "b", "d"], {"a", "b"})
    assert inverted == 1 and comparable == 4


def test_a_query_with_no_gold_retrieved_yields_no_evidence():
    """Not zero disagreement — no evidence. Scoring the retriever's miss as the teacher agreeing
    is how a flattering rate gets built out of queries the teacher never had a chance on."""
    assert disagreement(["c", "d"], {"a", "b"}) == (0, 0)


def test_a_query_where_everything_is_gold_yields_no_evidence_either():
    assert disagreement(["a", "b"], {"a", "b"}) == (0, 0)


# ── one call ─────────────────────────────────────────────────────────────────────────────────
class _Q:
    def __init__(self, qid, family, text, gold_facts):
        self.question_id, self.family, self.text = qid, family, text
        self.gold_facts = gold_facts


class _P:
    def __init__(self, text):
        self.text = text


class _Corpus:
    """Just enough corpus: passage texts and one relevance function."""

    def __init__(self, gold):
        self.passages = {f"p{i}": _P(f"passage {i} text") for i in range(20)}
        self._gold = gold

    def relevant_passages(self, question):
        return set(self._gold)

    def hash(self):
        return "deadbeefcafe"


class _Index:
    def __init__(self, ranking):
        self.ranking = ranking

    def search(self, query, k):
        return list(self.ranking[:k])


def _question(qid="q-1"):
    return _Q(qid, "procedure_lookup", "how do we drain a node?", ["f1"])


def test_a_malformed_reply_is_recorded_and_not_raised():
    """The run has to survive it and report the rate. `ranked` is null so nothing downstream can
    mistake the record for a judgment."""
    model = ScriptedModel(["I decline to rank these."])
    record = judge_one(model, _Corpus({"p0"}), _question(), ["p0", "p1", "p2"])
    assert record["ranked"] is None
    assert record["malformed"]
    assert record["raw"] == "I decline to rank these."


def test_the_ordering_maps_back_through_the_presented_order():
    """The teacher's labels index the shuffled presentation, not the retrieved list. Getting this
    wrong yields a valid-looking ranking of the wrong passages."""
    retrieved = ["p0", "p1", "p2"]
    shown = [retrieved[i] for i in presentation_order("q-1", 3)]
    model = ScriptedModel(["3,2,1"])
    record = judge_one(model, _Corpus({"p0"}), _question(), retrieved)
    assert record["presented"] == shown
    assert record["ranked"] == list(reversed(shown))


def test_the_prompt_never_shows_the_model_a_passage_id():
    """Passage ids invite a plausible-but-absent id in the reply, which is a hallucination the
    parser then has to tell from a typo. Labels are positions."""
    model = ScriptedModel(["1,2,3"])
    judge_one(model, _Corpus({"p0"}), _question(), ["p0", "p1", "p2"])
    sent = json.dumps(model.calls[0])
    assert "p0" not in sent and "p1" not in sent


def test_an_echoed_retriever_order_is_flagged():
    retrieved = ["p0", "p1", "p2"]
    order = presentation_order("q-1", 3)
    # Reply that reconstructs the retrieved order out of the shuffled presentation.
    labels = ",".join(str(order.index(i) + 1) for i in range(3))
    record = judge_one(ScriptedModel([labels]), _Corpus({"p0"}), _question(), retrieved)
    assert record["ranked"] == retrieved
    assert record["echoed_retriever_order"] is True


# ── the reported numbers ──────────────────────────────────────────────────────────────────────
def _record(qid, inverted, comparable, family="procedure_lookup", **kw):
    base = {
        "question_id": qid, "family": family, "ranked": ["p0"], "malformed": None,
        "inverted_pairs": inverted, "comparable_pairs": comparable, "cost_usd": 0.001,
        "priced": True, "teacher_ndcg": 0.9, "retriever_ndcg": 0.8,
        "echoed_retriever_order": False,
    }
    return {**base, **kw}


def test_queries_with_no_comparable_pair_stay_out_of_the_denominator():
    """The rate is over pairs, from the queries that had one. Folding in the queries that had
    none would move the rate by changing a denominator that describes nothing."""
    stats = summarize([_record("a", 1, 10), _record("b", 0, 0)])
    assert stats["comparable_pairs"] == 10
    assert stats["disagreement_rate"] == 0.1
    assert stats["queries_with_a_comparable_pair"] == 1
    assert stats["queries_without_a_comparable_pair"] == 1


def test_a_malformed_record_counts_in_its_own_rate_and_not_as_a_judgment():
    stats = summarize([_record("a", 1, 10),
                       _record("b", 0, 0, ranked=None, malformed="bad")])
    assert stats["queries_judged"] == 1
    assert stats["queries_malformed"] == 1
    assert stats["malformed_rate"] == 0.5


def test_an_unpriced_provider_reports_no_cost_rather_than_zero():
    """A confident $0.0000 is a measurement. 'We cannot price this' is not the same claim."""
    stats = summarize([_record("a", 1, 10, priced=False, cost_usd=0.0)])
    assert stats["priced"] is False
    assert stats["cost_usd"] is None


def test_the_gate_fails_when_disagreement_exceeds_the_threshold():
    over = int(MAX_DISAGREEMENT * 100) + 5
    stats = summarize([_record(str(i), over, 100) for i in range(40)])
    assert verdicts(stats)["teacher_agrees_with_gold"] is False


def test_perfect_agreement_on_a_thin_sample_still_fails_the_gate():
    """A rate over four queries is not a rate. Without this the gate passes by accident on a
    sample too small to have failed."""
    stats = summarize([_record(str(i), 0, 10) for i in range(4)])
    assert stats["disagreement_rate"] == 0.0
    checks = verdicts(stats)
    assert checks["teacher_agrees_with_gold"] is True
    assert checks["enough_queries_carried_a_comparable_pair"] is False


def test_a_teacher_that_echoes_the_retriever_fails_even_at_zero_disagreement():
    stats = summarize([_record(str(i), 0, 10, echoed_retriever_order=True) for i in range(40)])
    assert stats["disagreement_rate"] == 0.0
    assert verdicts(stats)["teacher_did_not_echo_the_retriever"] is False


def test_per_family_rates_are_reported_separately():
    """Pitfall 9. An average hides the family where the teacher is wrong."""
    stats = summarize([_record("a", 0, 10, family="synthesis"),
                       _record("b", 10, 10, family="temporal_change")])
    assert stats["per_family"]["synthesis"]["disagreement"] == 0.0
    assert stats["per_family"]["temporal_change"]["disagreement"] == 1.0


# ── resume, budget, provider errors ───────────────────────────────────────────────────────────
def _collect(tmp_path, replies, qs, *, budget=None, done=None, ranking=None, cost=0.001):
    out = tmp_path / "judgments.jsonl"
    model = ScriptedModel(replies, cost=cost)
    records = collect(model, _Corpus({"p0"}), qs, _Index(ranking or ["p0", "p1", "p2"]),
                      out, budget_usd=budget, done=done or {})
    return records, out, model


def test_a_finished_query_is_not_bought_again(tmp_path):
    """Resume is the output file. A resume bug here does not crash — it re-bills."""
    done = {"q-1": _record("q-1", 1, 10)}
    records, _, model = _collect(tmp_path, ["1,2,3"], [_question("q-1"), _question("q-2")],
                                 done=done)
    assert model.i == 1                       # one call, for q-2 only
    assert {r["question_id"] for r in records} == {"q-1", "q-2"}


def test_the_output_file_is_the_resume_state(tmp_path):
    records, out, _ = _collect(tmp_path, ["1,2,3"], [_question("q-1")])
    assert read_done(out).keys() == {"q-1"}
    assert len(records) == 1


def test_the_budget_stops_before_the_call_that_would_exceed_it(tmp_path):
    """Checked before, using the measured mean. A ceiling noticed after the fact is a report."""
    qs = [_question(f"q-{i}") for i in range(10)]
    records, _, model = _collect(tmp_path, ["1,2,3"] * 10, qs, budget=0.0025, cost=0.001)
    assert len(records) == 2                  # third would cross 0.0025
    assert model.i == 2


def test_a_provider_error_leaves_the_query_out_so_the_next_run_retries_it(tmp_path):
    class _Boom:
        """Fails the first call the way a retried-out 5xx arrives, then behaves."""

        name = "boom"

        def __init__(self):
            self.i = 0

        def complete(self, messages):
            self.i += 1
            if self.i == 1:
                raise RuntimeError("giving up after 5 attempts — HTTP 503")
            return Reply(text="1,2,3", finish_reason="stop",
                         usage={"cost": 0.001, "priced": True, "model": "boom"})

    out = tmp_path / "judgments.jsonl"
    model = _Boom()
    records = collect(model, _Corpus({"p0"}), [_question("q-1"), _question("q-2")],
                      _Index(["p0", "p1", "p2"]), out, budget_usd=None, done={})
    assert [r["question_id"] for r in records] == ["q-2"]
    assert read_done(out).keys() == {"q-2"}


def test_a_fatal_provider_error_stops_the_whole_run(tmp_path):
    """Out of credit at query 1 is out of credit at query 500. Plodding on would write 499
    identical errors and report a teacher that failed everything."""
    class _Dead(ScriptedModel):
        def complete(self, messages):
            raise FatalProviderError("HTTP 402: out of credit")

    with pytest.raises(FatalProviderError):
        collect(_Dead([]), _Corpus({"p0"}), [_question("q-1")], _Index(["p0", "p1", "p2"]),
                tmp_path / "j.jsonl", budget_usd=None, done={})


def test_nothing_is_written_when_no_output_path_is_given(tmp_path):
    """--check-only and --pilot pass out=None. A check that wrote judgments would make the gate
    indistinguishable from the collection it gates."""
    model = ScriptedModel(["1,2,3"])
    records = collect(model, _Corpus({"p0"}), [_question("q-1")], _Index(["p0", "p1", "p2"]),
                      None, budget_usd=None, done={})
    assert len(records) == 1
    assert not list(Path(tmp_path).glob("*.jsonl"))
