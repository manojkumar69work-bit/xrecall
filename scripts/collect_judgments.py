"""Part 6 — collect listwise teacher judgments, after proving the teacher agrees with the gold.

Adapted from X-World's `collect_teacher.py`, which is where the resume, budget and pilot
machinery comes from. This is the script that spends money, so the decisions it encodes are
about not spending it twice and not lying about what it bought.

LISTWISE, AND THE CHOICE IS REPORTED

The spec offers pointwise (0-3 per pair) or listwise (an ordering of the 20). This is listwise:
one call per query instead of twenty, and an ordering carries the comparative signal a pairwise
RankNet loss actually trains on. Pointwise grades would have to be turned back into pairs
anyway, through a threshold nobody can defend. The choice is recorded in the output and in
`results/teacher_agreement.md` because the spec says to report which one was picked.

THE AGREEMENT CHECK GATES THE RUN — IT DOES NOT MERELY PRECEDE IT

Pitfall 16. The gold labels for these queries are already known, so the teacher can be graded
before it is trusted. `--check-only` runs the check alone; the full collection refuses to start
unless the check has passed on this corpus, this retriever and this model. A check that runs and
is then ignored is a line in a report, not a gate.

Disagreement is measured as a PAIRWISE INVERSION RATE: over all (gold, non-gold) pairs that both
appear in the retrieved top-20, the fraction the teacher orders non-gold-above-gold. That unit is
chosen because it is the unit the reranker's loss will use — measuring agreement in nDCG and then
training on pairs would put the gate and the objective in different currencies. nDCG@10 of the
teacher's ordering is reported alongside, through `metrics.ndcg_at_k` and not a second copy.

WHAT THE TEACHER CANNOT BE BLAMED FOR

The teacher only ever sees the top-20 the retriever handed it. When the retriever surfaced no
gold passage at all there is no (gold, non-gold) pair to invert, and scoring that query as
perfect agreement — or as total disagreement — would both be wrong. Those queries are counted
and excluded from the rate, and the count is reported next to it. A 4% disagreement rate over
the third of queries that had a pair is not a 4% disagreement rate.

UNANSWERABLE QUESTIONS ARE EXCLUDED, DELIBERATELY

Family 8 has no gold passages by construction. There is no ordering of 20 irrelevant passages
that agrees or disagrees with anything, so including them would dilute the rate with queries
that cannot inform it. The count is reported rather than quietly dropped. (Teaching the reranker
to push everything down on an unanswerable query is real signal — it belongs to Phase C's
abstention work, against the gold answer, not to a judgment collected here.)

THE PRESENTATION ORDER IS SHUFFLED, AND THAT IS NOT A DETAIL

If the 20 passages are shown in retriever rank order, the cheapest reply that looks correct is
the order they arrived in. A teacher that echoes the retriever produces judgments with no
information in them and an agreement rate that flatters the retriever instead of measuring the
teacher. The presentation order is therefore a deterministic per-query shuffle, seeded from the
question id so a rerun presents the same permutation, and it is written into the output so the
mapping back to passage ids stays exact and auditable.

`echoed_retriever_order` is reported for the same reason: if it is high, the judgments are close
to worthless no matter how good the agreement rate looks.

MONEY

  - **Cost is measured, never predicted.** `--pilot N` runs the first N queries of the split and
    extrapolates from what the provider actually charged. Token-price arithmetic is how you find
    out afterwards that reasoning tokens were billed separately.
  - **The budget is checked before the call, not after.** A ceiling that notices it has been
    exceeded is a report, not a ceiling.
  - **Resume is by question id, off the output file itself.** Append-only JSONL, flushed per
    query. No sidecar state to fall out of sync, so a crash — or a rate limit, or a laptop lid —
    costs at most the query in flight, and rerunning the same command picks up where it stopped.
    The alternative is discovering at query 500 that a resume bug re-ran and double-billed.
  - **A provider error is not a judgment.** A query whose call fails past its retries is left out
    of the output entirely so the next run retries it, rather than being written as an empty
    judgment that would pollute the agreement rate with the provider's downtime.
  - **Some refusals end the run.** No credit, a bad key, an unknown model, a spent daily quota —
    all as true at query 500 as at query 1. Those raise `FatalProviderError` and stop everything.

Typical use — check, measure, then commit:

    python -m scripts.collect_judgments --model x --check-only
    python -m scripts.collect_judgments --model x --pilot 25
    python -m scripts.collect_judgments --model x --budget-usd 20

Writes data/teacher_judgments.jsonl, results/teacher_agreement.csv and .md.
"""

raise NotImplementedError
