"""Metric definitions. One implementation each, imported everywhere.

Three layers, and the rule is that retrieval and end-to-end are reported SIDE BY SIDE
everywhere, never one alone. Per family, always — the average is for the abstract, the
per-family table is the result. Reporting only the average hides the two families where the
interesting components act, and it is the tell for a project that wasn't really measured
(pitfall 9).

Note on the split of responsibility with eval/run_eval.py: the maths lives here so it can ship
in the package and be reused by the leaderboard; run_eval.py is the only place these are
*invoked* to produce a reported number.
"""

import math

# The per-family answer type is declared by the generator, not re-decided here — see the
# Layer 2 banner. `questions` imports `graph` and nothing else in this package, so this does
# not close an import cycle, and it keeps the benchmark importable without torch.
from .questions import ANSWER_TYPE, UNANSWERABLE_MODES

# --------------------------------------------------------------------------------------
# Layer 1 — retrieval
# --------------------------------------------------------------------------------------

RECALL_KS = (1, 5, 20)


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Fraction of the gold set found in the top k.

    Check gold-set size against k before reporting: multi-hop and synthesis questions have far
    larger gold sets than a procedure lookup, and a family whose gold set exceeds k is
    unwinnable at that k. Report gold-set size per family alongside.

    An empty gold set returns 0.0 and the caller must exclude it. Family 8 (unanswerable) has an
    empty gold set by construction, so folding it into a retrieval average would drag the average
    down by however many unanswerable questions there happen to be — a number that says nothing
    about the retriever. Retrieval metrics are for families 1-7; family 8 is scored by
    `abstention_prf`.
    """
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def precision_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Fraction of the top k that is relevant.

    Reported alongside recall specifically because the two respond differently to a change in the
    gold-set *definition*: recall divides by |gold| and so moves when the definition changes the
    denominator, while precision divides by k and does not. `scripts/attack_relevance.py` turns on
    exactly that difference — see its docstring.
    """
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & gold) / min(k, max(1, len(retrieved)))


def discount(rank: int, k: int | None = None) -> float:
    """The nDCG position discount, 1 / log2(1 + rank), and 0.0 past `k` when a cutoff is given.

    Exposed rather than left inline because Part 6's pairwise loss needs it. That loss weights
    each (higher, lower) pair the teacher ordered by how much swapping the two would move
    nDCG@10 — which is this function's difference at the two ranks. Written a second time in the
    trainer it would be a copy that drifts, and the drift would be invisible: the loss would
    optimise one discount while the ablation table reported another, and both numbers would look
    reasonable. One discount, used by the metric and by the loss that optimises it.

    `k=None` means no cutoff, which is what `ndcg_at_k` wants — it has already truncated the list
    before it gets here. A cutoff is what the loss wants: a pair sitting entirely below rank k
    cannot move nDCG@k at all, so its weight is genuinely zero and not merely small.
    """
    if rank < 1 or (k is not None and rank > k):
        return 0.0
    return 1.0 / math.log2(1 + rank)


def ndcg_at_k(retrieved: list[str], gains: dict[str, int], k: int = 10) -> float:
    """Graded nDCG. `gains` is fact coverage per passage, from Corpus.fact_coverage().

    Graded rather than binary because the labels are already there — a passage covering 3 of 4
    gold facts genuinely is more relevant than one covering 1.

    Linear gain with a log2 discount: gain / log2(rank + 1). Linear rather than the 2^g - 1 form,
    because fact coverage is a count of facts and not an exponential relevance judgement — with
    gold sets up to 15 facts wide, 2^g would let one passage dominate the whole ideal ranking and
    nDCG would stop reflecting the rest of the list.
    """
    if not gains:
        return 0.0
    dcg = sum(
        gains.get(pid, 0) * discount(rank)
        for rank, pid in enumerate(retrieved[:k], start=1)
    )
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g * discount(rank) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def mrr(retrieved: list[str], gold: set[str]) -> float:
    """Reciprocal rank of the first gold hit. Measures a different failure than recall@k —
    recall asks whether the evidence was found at all, MRR asks how deep the user had to read.
    """
    for rank, pid in enumerate(retrieved, start=1):
        if pid in gold:
            return 1.0 / rank
    return 0.0


# --------------------------------------------------------------------------------------
# Layer 2 — end-to-end (per family, by answer type)
#
# Which metric a family gets is not a choice made here: `questions.ANSWER_TYPE` already
# declares it, and this layer switches on that. Two places to decide that family 6 is a
# boolean is one place for the generator and the scorer to disagree about what the answer
# even is — and that disagreement reads as a model failure, not as a bug.
#
# Every scorer below is judge-free. That is the whole reason the fact table exists: six of
# the eight families have answers that are entity ids, change ids, dates or a boolean, and
# an LLM judge in the headline number would throw away provenance that was built on purpose
# (pitfall 11). Family 7's prose summary is the single exception and it does not live here —
# it is a separate flagged column in run_eval, never folded into these numbers.
# --------------------------------------------------------------------------------------

# What `retrieval/answer.py:answer()` returns, spelled once. Validated rather than trusted:
# a prediction missing `cited_passage_ids` would otherwise score as an answer that cited
# nothing, which is a grounding failure the answerer never actually committed.
PREDICTION_KEYS = ("answer", "cited_passage_ids", "abstained")

# Keys that must NEVER appear in a prediction reaching this layer. A judged score arriving
# here would be averaged into the headline by the next honest-looking line of aggregation
# code, and pitfall 11 is exactly that line. Refused loudly instead.
JUDGED_KEYS = ("judged_score", "judge", "judge_score", "llm_score")


def _as_item_set(answer) -> set:
    """Shape a family's answer into the set the F1 is computed over.

    A dict becomes `(key, value)` PAIRS, not keys. Family 7's answer type is
    `item_set_with_status`: "every action item from Q1 db-primary incidents, AND WHICH ARE
    STILL OPEN". Scoring the ids alone would hand full marks to a system that found every
    action item and got every status backwards, which is the half of that question a reader
    actually cares about.

    The cost of pairing is that one wrong status is charged twice — once as a false positive
    and once as a false negative. That is why `end_to_end` reports the id-only F1 beside the
    paired one: the pair is the score, and the gap between the two numbers says whether a
    low score was a retrieval failure or a status failure. One number cannot say both.

    A scalar becomes a one-element set so families 2 and 6 can travel through the same
    arithmetic; `None` becomes the empty set.
    """
    if answer is None:
        return set()
    if isinstance(answer, dict):
        return {(k, v) for k, v in answer.items()}
    if isinstance(answer, (list, tuple, set, frozenset)):
        return set(answer)
    return {answer}


def _ids_only(answer) -> set:
    """The item ids alone — the family-7 diagnostic half of `_as_item_set`.

    A dict answer gives its keys; a set of `(id, status)` pairs gives the ids; anything else
    is already a set of ids and passes through.
    """
    items = _as_item_set(answer)
    if items and all(isinstance(i, tuple) and len(i) == 2 for i in items):
        return {i[0] for i in items}
    return items


def set_f1(predicted, gold) -> tuple[float, float, float]:
    """Exact set P/R/F1 — families 3, 4, 5, 7. No judge involved.

    An empty prediction scores precision 0.0, not the vacuous 1.0 that "no false positives"
    would technically justify. A system that answers nothing is not a precise system, and
    the place where answering nothing is supposed to show up is `false_abstain_rate` — not
    as a perfect precision score that survives into an average.

    Both sets empty returns 1.0 across, which is correct for an abstention on an
    unanswerable question and is also why family 8 never reaches this function: it is scored
    by `abstention_prf`, and `end_to_end` routes it there.
    """
    p_set, g_set = _as_item_set(predicted), _as_item_set(gold)
    if not p_set and not g_set:
        return 1.0, 1.0, 1.0
    hits = len(p_set & g_set)
    precision = hits / len(p_set) if p_set else 0.0
    recall = hits / len(g_set) if g_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def exact_match(predicted, gold) -> bool:
    """Family 6 (boolean + citations). The citation half is scored by citation_prf below.

    The type is checked, not just the value. In Python `True == 1` and `False == 0`, so an
    answerer that returned 1 for "yes" would score correct here and an answerer that
    returned the string "yes" would score wrong — the same intent, two different marks,
    decided by a formatting choice nobody wrote down. Requiring `bool` against a `bool` gold
    makes the answer format a decision instead of an accident.

    Family 6's end-to-end number is this AND the citations, reported side by side: "can we
    deploy billing during the freeze?" answered correctly while citing the wrong clause is a
    guess that happened to land, and the freeze-exception clause is in the gold fact set
    precisely so that shows.
    """
    if isinstance(gold, bool) or isinstance(predicted, bool):
        return isinstance(predicted, bool) and isinstance(gold, bool) and predicted == gold
    return predicted == gold


# --------------------------------------------------------------------------------------
# Layer 3 — grounding
# --------------------------------------------------------------------------------------

def citation_prf(cited: list[str], gold: set[str]) -> tuple[float, float, float]:
    """Citation precision/recall against the fact-expanded gold passage set.

    `cited` is de-duplicated first. Citing the same passage three times would otherwise
    change the precision denominator without changing what the answer was grounded in.

    No citations returns 0.0 precision rather than treating the empty set as vacuously
    perfect — an uncited answer is an ungrounded answer, and vacuous precision is how a
    grounding metric gets gamed by a system that simply stops citing.

    An empty `gold` returns zeros and the caller must exclude it, exactly as `recall_at_k`
    does: family 8 has no gold passages by construction, so a citation score over it would
    be a number about nothing. `end_to_end` excludes it.
    """
    cited_set = set(cited)
    if not cited_set or not gold:
        return 0.0, 0.0, 0.0
    hits = len(cited_set & gold)
    precision = hits / len(cited_set)
    recall = hits / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def unsupported_claims(claims: list[dict], cited: list[str], corpus) -> dict:
    """The strict grounding check, with its denominator attached.

    A claim is `{"fact_id": str | None, "text": str}`. Where `fact_id` is set, support is
    decided by the fact table and nothing else: the claim is supported if any cited passage
    carries that fact. That is the strict version the spec asks for, and it exists only
    because provenance was built in — no entailment model, no judge, no prompt.

    Three outcomes, counted separately because they are three different bugs:

      - `unsupported` — the fact is real and no cited passage carries it. The answer asserted
        something its own citations do not support. This is the number the rate reports.
      - `unjudgeable` — no `fact_id`. Family 7's prose summary lands here and cannot be
        checked without a judge, so it is excluded from the rate and counted instead. A rate
        that quietly averaged prose in would be an LLM judge in the headline wearing a
        percentage sign.
      - `unknown_fact_id` — a `fact_id` the corpus does not have. Counted as unsupported,
        because the claim cites a fact that does not exist, AND reported on its own line: it
        is almost always a claim-extraction bug, and a bug is not a grounding result.
    """
    cited_set = set(cited)
    unsupported = unjudgeable = unknown = 0
    for claim in claims:
        fact_id = claim.get("fact_id")
        if fact_id is None:
            unjudgeable += 1
            continue
        fact = corpus.facts.get(fact_id)
        if fact is None:
            unknown += 1
            unsupported += 1
            continue
        if not cited_set & set(fact.passage_ids):
            unsupported += 1
    checkable = len(claims) - unjudgeable
    return {
        "claims": len(claims),
        "checkable": checkable,
        "unsupported": unsupported,
        "unjudgeable": unjudgeable,
        "unknown_fact_ids": unknown,
        "rate": unsupported / checkable if checkable else None,
    }


def unsupported_claim_rate(claims: list[dict], cited: list[str], corpus) -> float | None:
    """Fraction of claims in the answer not entailed by any cited passage.

    Because provenance exists, the STRICT version is computable for the structured families
    without a judge: does the claimed fact appear in the fact table for those passages? Use
    the strict version wherever the family allows it, and flag the rest.

    Returns `None` — not 0.0 — when no claim was checkable. A rate over zero claims printed
    as 0.0 reads as "nothing unsupported" when the honest statement is "nothing was checked",
    and those two sentences belong in different columns. `unsupported_claims` carries the
    denominator for the report; this is the thin wrapper that keeps the published name.
    """
    return unsupported_claims(claims, cited, corpus)["rate"]


# --------------------------------------------------------------------------------------
# Layer 4 — abstention
# --------------------------------------------------------------------------------------

def _prediction_for(predictions, question) -> dict:
    """Predictions are keyed by question_id, never zipped positionally.

    Two parallel lists silently mis-align the moment either is filtered or re-sorted, and
    the failure is invisible: every question still gets a prediction, just not its own. In
    this project that would land family 8's abstentions on answerable questions and report
    a system that abstains correctly on facts it actually retrieved.
    """
    try:
        return predictions[question.question_id]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            f"no prediction for {question.question_id}; predictions must be a mapping of "
            f"question_id -> prediction, not a positional sequence") from exc


def abstention_prf(predictions, questions) -> dict:
    """Abstention precision/recall on family 8, split by UNANSWERABLE_MODES.

    MUST be reported with `false_abstain_rate` on families 1-7. A system that abstains on
    everything scores perfectly on one and catastrophically on the other; either number
    alone means nothing — so the pairing is enforced here rather than requested: the rate is
    computed and returned inside this dict, and a caller cannot obtain the P/R without it.

    Precision is `None` when the system never abstained, rather than 1.0. Perfect precision
    over zero abstentions describes a system that does not abstain at all, and the recall
    column already says that.

    The two modes are reported separately because `nonexistent_entity` is easy — nothing in
    the corpus mentions the service, so almost any threshold catches it — while
    `plausible_but_absent` is the hard half and the only one that measures anything. One
    collapsed number is a mode mix, and the mix is a property of the generator.

    Any threshold behind this is tuned on DEV and reported on TEST, once (pitfall 13).
    """
    unanswerable = [q for q in questions if ANSWER_TYPE[q.family] == "abstain"]
    answerable = [q for q in questions if ANSWER_TYPE[q.family] != "abstain"]

    abstained = [q for q in questions if _prediction_for(predictions, q)["abstained"]]
    true_abstentions = [q for q in abstained if ANSWER_TYPE[q.family] == "abstain"]

    precision = len(true_abstentions) / len(abstained) if abstained else None
    recall = len(true_abstentions) / len(unanswerable) if unanswerable else 0.0
    if precision is None:
        f1 = None
    elif precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    by_mode = {}
    for mode in UNANSWERABLE_MODES:
        in_mode = [q for q in unanswerable if q.mode == mode]
        hits = [q for q in in_mode if _prediction_for(predictions, q)["abstained"]]
        by_mode[mode] = {
            "n": len(in_mode),
            "recall": len(hits) / len(in_mode) if in_mode else 0.0,
        }

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "unanswerable_n": len(unanswerable),
        "answerable_n": len(answerable),
        "abstained_n": len(abstained),
        "true_abstentions": len(true_abstentions),
        "by_mode": by_mode,
        # Not optional, not a courtesy: see the docstring.
        "false_abstain_rate": false_abstain_rate(predictions, questions),
    }


def false_abstain_rate(predictions, questions) -> float:
    """Rate of abstaining on answerable questions (families 1-7).

    The denominator is answerable questions, not all of them, so this number does not move
    when the split happens to contain more or fewer family-8 items — which is the only way
    it stays comparable across cohorts.

    With no answerable question in `questions` there is nothing to falsely abstain on and
    this is 0.0; run_eval always scores the full family set, so that case is a unit test
    rather than a report.
    """
    answerable = [q for q in questions if ANSWER_TYPE[q.family] != "abstain"]
    if not answerable:
        return 0.0
    abstained = sum(1 for q in answerable if _prediction_for(predictions, q)["abstained"])
    return abstained / len(answerable)


# --------------------------------------------------------------------------------------
# The dispatcher — one question, one prediction, every layer that applies to it
#
# run_eval aggregates these per family. It is the only invoker; this is the only place the
# per-family metric choice is made.
# --------------------------------------------------------------------------------------

def end_to_end(question, prediction: dict, corpus) -> dict:
    """Score one prediction against one question, at whatever layers its family supports.

    Returns a flat dict so a row of `results/` is a dict lookup and not an unpacking
    convention. `score` is the family's headline end-to-end number; the P/R/F1 and grounding
    columns travel beside it, never instead of it.

    Three routing rules, each of which is a claim the table would otherwise get wrong:

      - Family 8 is NOT scored here. Its correct answer is an abstention, which is a
        set-level property (precision needs the answerable questions too), so it routes to
        `abstention_prf` and this returns `score=None` with `scored_by` saying where it went.
      - An abstention on an ANSWERABLE question scores 0.0. It is a miss, not an exclusion —
        excluding it would let a system raise its average by refusing the questions it finds
        hard, which is the failure `false_abstain_rate` exists to catch and which must not
        also be rewarded here.
      - For `passage_set` families the answer IS the passage set, so the end-to-end recall
        and the citation recall are the same number by construction. It is computed once and
        both columns point at it, rather than computed twice and left to drift.
    """
    missing = [k for k in PREDICTION_KEYS if k not in prediction]
    if missing:
        raise ValueError(f"prediction for {question.question_id} is missing {missing}")
    judged = [k for k in JUDGED_KEYS if k in prediction]
    if judged:
        raise ValueError(
            f"prediction for {question.question_id} carries {judged}: a judged score must stay "
            f"in its own flagged column and never reach the end-to-end layer (pitfall 11)")

    answer_type = ANSWER_TYPE[question.family]
    cited = prediction["cited_passage_ids"]
    gold_passages = corpus.relevant_passages(question)
    row = {
        "question_id": question.question_id,
        "family": question.family,
        "answer_type": answer_type,
        "abstained": bool(prediction["abstained"]),
        "scored_by": "end_to_end",
        "score": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "citation_precision": None,
        "citation_recall": None,
        "citation_f1": None,
        "unsupported_claim_rate": None,
        "ids_only_f1": None,
        "answer_value_match": None,
    }

    if answer_type == "abstain":
        row["scored_by"] = "abstention_prf"
        return row

    if row["abstained"]:
        row.update(score=0.0, precision=0.0, recall=0.0, f1=0.0)
        return row

    if gold_passages:
        c_p, c_r, c_f1 = citation_prf(cited, gold_passages)
        row.update(citation_precision=c_p, citation_recall=c_r, citation_f1=c_f1)
    if prediction.get("claims") is not None:
        row["unsupported_claim_rate"] = unsupported_claim_rate(
            prediction["claims"], cited, corpus)

    if answer_type == "passage_set":
        # Same number, computed once. Families 1 and 2 are answered BY the passage set.
        row.update(
            score=row["citation_recall"],
            precision=row["citation_precision"],
            recall=row["citation_recall"],
            f1=row["citation_f1"],
        )
        # Family 2 also carries a scalar gold answer — the threshold or rotation that
        # separates the right service's runbook from its near-identical siblings. Free to
        # check and judge-free, so it is reported; it is not the headline, because the spec
        # scores families 1 and 2 by passage recall and the two families must stay
        # comparable to each other.
        if question.gold_answer is not None:
            row["answer_value_match"] = exact_match(prediction["answer"], question.gold_answer)
        return row

    if answer_type == "boolean_with_citations":
        match = exact_match(prediction["answer"], question.gold_answer)
        row.update(score=float(match), answer_value_match=match)
        return row

    p, r, f1 = set_f1(prediction["answer"], question.gold_answer)
    row.update(score=f1, precision=p, recall=r, f1=f1)
    if answer_type == "item_set_with_status":
        # The diagnostic that separates "did not find the action items" from "found them and
        # got the statuses wrong". See `_as_item_set`.
        row["ids_only_f1"] = set_f1(
            _ids_only(prediction["answer"]), _ids_only(question.gold_answer))[2]
    return row
