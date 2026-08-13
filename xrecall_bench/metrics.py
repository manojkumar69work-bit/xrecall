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


def ndcg_at_k(retrieved: list[str], gains: dict[str, int], k: int = 10) -> float:
    """Graded nDCG. `gains` is fact coverage per passage, from Corpus.fact_coverage().

    Graded rather than binary because the labels are already there — a passage covering 3 of 4
    gold facts genuinely is more relevant than one covering 1.

    Linear gain with a log2 discount: gain / log2(rank + 1). Linear rather than the 2^g - 1 form,
    because fact coverage is a count of facts and not an exponential relevance judgement — with
    gold sets up to 15 facts wide, 2^g would let one passage dominate the whole ideal ranking and
    nDCG would stop reflecting the rest of the list.
    """
    import math

    if not gains:
        return 0.0
    dcg = sum(
        gains.get(pid, 0) / math.log2(rank + 1)
        for rank, pid in enumerate(retrieved[:k], start=1)
    )
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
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
# --------------------------------------------------------------------------------------

def set_f1(predicted: set, gold: set) -> tuple[float, float, float]:
    """Exact set P/R/F1 — families 3, 4, 5, 7. No judge involved."""
    raise NotImplementedError


def exact_match(predicted, gold) -> bool:
    """Family 6 (boolean + citations). The citation half is scored by citation_prf below."""
    raise NotImplementedError


# --------------------------------------------------------------------------------------
# Layer 3 — grounding
# --------------------------------------------------------------------------------------

def citation_prf(cited: list[str], gold: set[str]) -> tuple[float, float, float]:
    """Citation precision/recall against the fact-expanded gold passage set."""
    raise NotImplementedError


def unsupported_claim_rate(claims: list[dict], cited: list[str], corpus) -> float:
    """Fraction of claims in the answer not entailed by any cited passage.

    Because provenance exists, the STRICT version is computable for the structured families
    without a judge: does the claimed fact appear in the fact table for those passages? Use the
    strict version wherever the family allows it, and flag the rest.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------------------
# Layer 4 — abstention
# --------------------------------------------------------------------------------------

def abstention_prf(predictions, questions) -> dict:
    """Abstention precision/recall on family 8, split by UNANSWERABLE_MODES.

    MUST be reported with `false_abstain_rate` on families 1-7. A system that abstains on
    everything scores perfectly on one and catastrophically on the other; either number alone
    means nothing.

    Any threshold behind this is tuned on DEV and reported on TEST, once (pitfall 13).
    """
    raise NotImplementedError


def false_abstain_rate(predictions, questions) -> float:
    """Rate of abstaining on answerable questions (families 1-7)."""
    raise NotImplementedError
