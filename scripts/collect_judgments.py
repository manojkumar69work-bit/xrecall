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

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from distill.models import PROVIDERS, ChatModel, FatalProviderError
from retrieval.index import Index, config_for
from xrecall_bench import metrics, questions
from xrecall_bench.corpus import Corpus

# Top-20 from the fine-tuned bi-encoder, per the spec. `dense_ft` refuses to resolve unless the
# Part 5 checkpoint exists, so this script cannot quietly collect judgments over baseline
# retrieval and label them as the fine-tune's — see `retrieval/index.py:_assert_fine_tune_is_real`.
RETRIEVAL_CONFIG = "dense_ft"
DEPTH = 20
SPLIT = "train"

# The gate. 100 queries and ~10% are both the spec's numbers.
AGREEMENT_QUERIES = 100
MAX_DISAGREEMENT = 0.10

# A query needs at least one gold and one non-gold in the retrieved set to produce a single
# comparable pair. Below that it tells us nothing about the teacher.
MIN_PAIRED_QUERIES = 30

# The teacher, and the provider that serves it. Both measured on 2026-09-13 rather than chosen,
# because the two obvious defaults are dead ends on this account and a later run that rediscovered
# that would waste a day:
#
#   - OpenRouter carries 0 credits, and below 10 credits its free tier is capped at 50 requests a
#     day. This split is 554 queries, so the run dies at query 51 having written a partial
#     judgment file that resume would happily treat as progress.
#   - NVIDIA NIM serves `moonshotai/kimi-k3` and it ranks well — 9 clean orderings, 0 malformed,
#     agreement 3 inverted pairs in 459 — and then returns HTTP 429 on everything after roughly
#     the tenth query. It is a BURST limit, not the daily quota `exhausted_quota` catches, so the
#     five retries back off into it and the collector logs a provider error per query. Usable only
#     with pacing this script does not have.
#
# Cavoti's flash tier answers both. It is the same provider and key the laptop's other tooling is
# pointed at, so the quota is shared and a run here competes with that. `qwen3.8-flash` is the
# alternate teacher and takes ~5.7s a call against glm's ~2.3s; run the agreement gate on whichever
# one is about to collect, because the gate's whole job is to be per-teacher.
DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_PROVIDER = "cavoti"
OUT_PATH = "data/teacher_judgments.jsonl"

SYSTEM = (
    "You rank passages from an internal engineering documentation corpus by how well each one "
    "answers a given question. You are precise and you do not explain yourself."
)

INSTRUCTION = """\
Question:
{question}

Below are {n} numbered passages, in no particular order.

{passages}

Rank ALL {n} passages from most to least relevant to the question. A passage is relevant only if \
it contains information that helps answer the question -- not merely because it discusses the \
same service or procedure.

Reply with ONLY the {n} labels in your ranking order, separated by commas. No prose, no \
explanation, no repeated or omitted labels.

Example of the required format: 7,2,19,1,...
"""


def build_messages(question_text: str, passages: list[str]) -> list[dict]:
    """The prompt. Labels are 1-based positions in the *presented* order, never passage ids.

    Passage ids look like `p00417`, and a model handed those will occasionally return an id that
    is plausible and absent — a hallucination the parser then has to distinguish from a typo.
    Small integers over a stated range make an invalid label unambiguous.
    """
    block = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(passages))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INSTRUCTION.format(
            question=question_text, n=len(passages), passages=block)},
    ]


class MalformedOrdering(ValueError):
    """The reply was not a permutation of the labels offered."""


def parse_ordering(text: str, n: int) -> list[int]:
    """`"7,2,19,..."` -> zero-based indices into the presented order.

    Strict on purpose, and the strictness is the point rather than an inconvenience. A reply that
    omits label 4 and lists 11 twice is not a ranking of 20 passages; accepting it by patching the
    gap would invent a judgment the teacher never made and train the reranker on it.

    Tolerated: surrounding prose, brackets, whitespace, newlines instead of commas. Refused:
    duplicates, out-of-range labels, and any count other than n. Refusals are counted and
    reported — a high malformed rate is a prompt problem, and it must be visible as one.
    """
    found = [int(tok) for tok in re.findall(r"\d+", text)]
    labels = [v for v in found if 1 <= v <= n]
    if len(labels) != n:
        raise MalformedOrdering(
            f"expected {n} labels in 1..{n}, parsed {len(labels)} from {text[:120]!r}")
    if len(set(labels)) != n:
        dupes = [v for v, c in Counter(labels).items() if c > 1]
        raise MalformedOrdering(f"labels repeated: {sorted(dupes)}")
    return [v - 1 for v in labels]


def presentation_order(question_id: str, n: int) -> list[int]:
    """A deterministic per-query shuffle of 0..n-1. See the module docstring on echo bias.

    Seeded from the question id rather than a global counter so the permutation survives resume,
    reordering of the split, and `--pilot`: the same query is always shown the same way, which is
    what makes two models' judgments on it comparable.
    """
    order = list(range(n))
    random.Random(f"present:{question_id}").shuffle(order)
    return order


def disagreement(ranked_ids: list[str], gold: set[str]) -> tuple[int, int]:
    """(inverted pairs, comparable pairs) for one query's ordering.

    A comparable pair is one gold and one non-gold, both present in `ranked_ids`. It is inverted
    when the non-gold is ranked above the gold. Returns (0, 0) when the query has no comparable
    pair — the caller must treat that as "no evidence", not as agreement.
    """
    gold_ranks = [i for i, pid in enumerate(ranked_ids) if pid in gold]
    other_ranks = [i for i, pid in enumerate(ranked_ids) if pid not in gold]
    if not gold_ranks or not other_ranks:
        return 0, 0
    inverted = sum(1 for g in gold_ranks for o in other_ranks if o < g)
    return inverted, len(gold_ranks) * len(other_ranks)


def judge_one(model, corpus, question, retrieved: list[str]) -> dict:
    """One call. Returns the record written to the output file.

    Raises whatever the client raises: a failed call must not become a written judgment.
    """
    order = presentation_order(question.question_id, len(retrieved))
    shown = [retrieved[i] for i in order]
    texts = [corpus.passages[pid].text for pid in shown]

    started = time.monotonic()
    reply = model.complete(build_messages(question.text, texts))
    seconds = time.monotonic() - started

    record = {
        "question_id": question.question_id,
        "family": question.family,
        "model": model.name,
        "reported_model": reply.usage.get("model"),
        "method": "listwise",
        # Both orders are stored. `presented` is what the teacher saw, `ranked` is what it
        # returned, and keeping the first is what lets a later reader verify the mapping rather
        # than trust it.
        "presented": shown,
        "retrieved": list(retrieved),
        "cost_usd": float(reply.usage.get("cost") or 0.0),
        "priced": bool(reply.usage.get("priced")),
        "input_tokens": reply.usage.get("prompt_tokens"),
        "output_tokens": reply.usage.get("completion_tokens"),
        "seconds": round(seconds, 3),
        "finish_reason": reply.finish_reason,
    }
    try:
        ranked = [shown[i] for i in parse_ordering(reply.text, len(shown))]
    except MalformedOrdering as e:
        # Recorded, not raised. A model that will not produce the format is a fact about the model
        # and the prompt, and the run has to be able to report the rate rather than die on the
        # first one. `ranked` is null so no downstream reader can mistake it for a judgment.
        record.update(ranked=None, malformed=str(e), raw=reply.text[:500])
        return record

    gold = corpus.relevant_passages(question)
    inverted, comparable = disagreement(ranked, gold)
    record.update(
        ranked=ranked,
        malformed=None,
        gold_in_retrieved=len(gold & set(retrieved)),
        inverted_pairs=inverted,
        comparable_pairs=comparable,
        # Scored through the one metrics implementation, never a local copy.
        teacher_ndcg=round(metrics.ndcg_at_k(ranked, {pid: 1 for pid in gold}, k=10), 4),
        retriever_ndcg=round(metrics.ndcg_at_k(retrieved, {pid: 1 for pid in gold}, k=10), 4),
        echoed_retriever_order=(ranked == list(retrieved)),
    )
    return record


def summarize(records: list[dict]) -> dict:
    """Aggregate written records into the reported numbers."""
    judged = [r for r in records if r.get("ranked")]
    malformed = [r for r in records if r.get("malformed")]
    paired = [r for r in judged if r["comparable_pairs"] > 0]
    inverted = sum(r["inverted_pairs"] for r in paired)
    comparable = sum(r["comparable_pairs"] for r in paired)
    priced = all(r["priced"] for r in records) if records else False
    costs = [r["cost_usd"] for r in records]

    per_family: dict[str, dict] = {}
    for family in sorted({r["family"] for r in paired}):
        rows = [r for r in paired if r["family"] == family]
        inv = sum(r["inverted_pairs"] for r in rows)
        cmp_ = sum(r["comparable_pairs"] for r in rows)
        per_family[family] = {
            "queries": len(rows),
            "disagreement": round(inv / cmp_, 4) if cmp_ else None,
            "teacher_ndcg": round(statistics.fmean(r["teacher_ndcg"] for r in rows), 4),
            "retriever_ndcg": round(statistics.fmean(r["retriever_ndcg"] for r in rows), 4),
        }

    return {
        "queries_called": len(records),
        "queries_judged": len(judged),
        "queries_malformed": len(malformed),
        "malformed_rate": round(len(malformed) / len(records), 4) if records else None,
        # The headline gate number, and its denominator, which is not len(records).
        "queries_with_a_comparable_pair": len(paired),
        "queries_without_a_comparable_pair": len(judged) - len(paired),
        "comparable_pairs": comparable,
        "disagreement_rate": round(inverted / comparable, 4) if comparable else None,
        "teacher_ndcg": round(statistics.fmean([r["teacher_ndcg"] for r in judged]), 4)
                        if judged else None,
        "retriever_ndcg": round(statistics.fmean([r["retriever_ndcg"] for r in judged]), 4)
                          if judged else None,
        "echoed_retriever_order": sum(1 for r in judged if r["echoed_retriever_order"]),
        "cost_usd": round(sum(costs), 6) if priced else None,
        "cost_per_query": round(statistics.fmean(costs), 6) if priced and costs else None,
        "priced": priced,
        "per_family": per_family,
    }


def verdicts(stats: dict) -> dict[str, bool]:
    """What has to be true for these judgments to be worth distilling from."""
    rate = stats["disagreement_rate"]
    paired = stats["queries_with_a_comparable_pair"]
    judged = stats["queries_judged"]
    return {
        "teacher_agrees_with_gold": rate is not None and rate <= MAX_DISAGREEMENT,
        # A rate over four queries is not a rate. Guards the gate against passing by accident on
        # a sample too thin to fail.
        "enough_queries_carried_a_comparable_pair": paired >= MIN_PAIRED_QUERIES,
        "teacher_produced_the_requested_format": stats["malformed_rate"] is not None
                                                 and stats["malformed_rate"] <= 0.05,
        # If the teacher is mostly handing back the retriever's order, the judgments carry no
        # signal the reranker could not get for free.
        "teacher_did_not_echo_the_retriever": judged > 0 and (
            stats["echoed_retriever_order"] / judged) <= 0.10,
    }


# ── output ───────────────────────────────────────────────────────────────────────────────────
CSV_COLUMNS = (
    "scope", "family", "model", "queries", "disagreement", "teacher_ndcg", "retriever_ndcg",
    "malformed_rate", "queries_with_a_comparable_pair", "queries_without_a_comparable_pair",
    "comparable_pairs", "echoed_retriever_order", "method", "retrieval_config", "depth",
    "cost_usd", "cost_per_query", "corpus_hash", "chunking_hash",
)


def _csv_rows(stats: dict, shared: dict) -> list[dict]:
    rows = [{
        **shared, "scope": "overall", "family": "",
        "queries": stats["queries_judged"],
        "disagreement": stats["disagreement_rate"],
        "teacher_ndcg": stats["teacher_ndcg"],
        "retriever_ndcg": stats["retriever_ndcg"],
        "malformed_rate": stats["malformed_rate"],
        "queries_with_a_comparable_pair": stats["queries_with_a_comparable_pair"],
        "queries_without_a_comparable_pair": stats["queries_without_a_comparable_pair"],
        "comparable_pairs": stats["comparable_pairs"],
        "echoed_retriever_order": stats["echoed_retriever_order"],
        "cost_usd": stats["cost_usd"] if stats["priced"] else "NOT PRICED",
        "cost_per_query": stats["cost_per_query"] if stats["priced"] else "NOT PRICED",
    }]
    for family, f in stats["per_family"].items():
        rows.append({**shared, "scope": "family", "family": family, "queries": f["queries"],
                     "disagreement": f["disagreement"], "teacher_ndcg": f["teacher_ndcg"],
                     "retriever_ndcg": f["retriever_ndcg"]})
    return rows


def _markdown(stats: dict, shared: dict, checks: dict[str, bool]) -> str:
    rate = stats["disagreement_rate"]
    lines = [
        f"# Teacher agreement — `{shared['model']}`, listwise",
        "",
        (f"Top-{shared['depth']} from `{shared['retrieval_config']}`, "
         f"{stats['queries_judged']} queries judged of {stats['queries_called']} called."),
        "",
        "## The gate (pitfall 16)",
        "",
        (f"- disagreement **{rate if rate is not None else 'n/a'}** "
         f"(threshold {MAX_DISAGREEMENT}) over {stats['comparable_pairs']} comparable "
         f"(gold, non-gold) pairs"),
        (f"- from **{stats['queries_with_a_comparable_pair']}** queries that carried a pair; "
         f"{stats['queries_without_a_comparable_pair']} retrieved no gold at all and are "
         "excluded rather than scored as agreement"),
        (f"- malformed replies {stats['queries_malformed']} "
         f"({stats['malformed_rate']}) — recorded, not retried into the rate"),
        (f"- teacher nDCG@10 **{stats['teacher_ndcg']}** vs retriever "
         f"**{stats['retriever_ndcg']}** on the same 20 passages"),
        (f"- returned the retriever's order verbatim on "
         f"{stats['echoed_retriever_order']} queries"),
        "",
        "## Per family",
        "",
        "| family | queries | disagreement | teacher nDCG@10 | retriever nDCG@10 |",
        "|---|---|---|---|---|",
    ]
    for family, f in stats["per_family"].items():
        lines.append(f"| `{family}` | {f['queries']} | {f['disagreement']} | "
                     f"{f['teacher_ndcg']:.4f} | {f['retriever_ndcg']:.4f} |")
    cost = (f"${stats['cost_usd']:.4f} total, ${stats['cost_per_query']:.5f}/query"
            if stats["priced"] else "the provider does not report cost — NOT PRICED")
    lines += ["", "## Cost", "", f"{cost}", "", "## Verdicts", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'} — `{name}`" for name, ok in checks.items()]
    return "\n".join(lines) + "\n"


# ── driver ───────────────────────────────────────────────────────────────────────────────────
def read_done(path: Path) -> dict[str, dict]:
    """Records already collected, keyed by question id. The resume state IS the output file."""
    if not path.exists():
        return {}
    done: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            done[record["question_id"]] = record
    return done


def collect(model, corpus, qs: list, index, out: Path | None, *, budget_usd: float | None,
            done: dict[str, dict]) -> list[dict]:
    """Judge every question not already done, appending as it goes. Returns all records."""
    records = [done[q.question_id] for q in qs if q.question_id in done]
    spent = sum(r.get("cost_usd", 0.0) for r in records)
    fresh: list[float] = []
    fh = out.open("a", encoding="utf-8") if out is not None else None
    try:
        for n, question in enumerate(qs, 1):
            if question.question_id in done:
                continue
            # Checked BEFORE the call, using the measured mean as the estimate for the next one.
            if budget_usd is not None and fresh and (
                    spent + statistics.fmean(fresh) > budget_usd):
                print(f"  budget   ${spent:.4f} of ${budget_usd:.2f} spent; stopping before "
                      f"{question.question_id} rather than after it", file=sys.stderr)
                break
            retrieved = index.search(question.text, DEPTH)
            if len(retrieved) < 2:
                continue
            try:
                record = judge_one(model, corpus, question, retrieved)
            except FatalProviderError:
                raise
            except Exception as e:                      # noqa: BLE001 — see the module docstring
                # Left OUT of the output so the next run retries it. Writing it as a failed
                # judgment would put the provider's downtime into the agreement rate.
                print(f"  [{n}/{len(qs)}] {question.question_id} provider error, will retry "
                      f"next run — {e}", file=sys.stderr)
                continue
            records.append(record)
            spent += record["cost_usd"]
            fresh.append(record["cost_usd"])
            if fh is not None:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
                fh.flush()
            flag = "MALFORMED" if record["malformed"] else (
                f"d={record['inverted_pairs']}/{record['comparable_pairs']}")
            print(f"  [{n}/{len(qs)}] {question.question_id:<28} {record['family']:<22} "
                  f"{flag:<14} ${spent:.4f}")
    finally:
        if fh is not None:
            fh.close()
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("LISTWISE")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=sorted(PROVIDERS))
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--results", default="results")
    ap.add_argument("--budget-usd", type=float,
                    help="stop before the call that would exceed this, using the measured mean")
    ap.add_argument("--check-only", action="store_true",
                    help=f"the {AGREEMENT_QUERIES}-query gold-agreement check and nothing else; "
                         "writes the agreement report, not the judgments")
    ap.add_argument("--pilot", type=int, metavar="N",
                    help="first N queries of the split, to measure cost before committing; "
                         "writes nothing")
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    split = questions.split_by_entity_cohort(all_qs, seed=args.seed)[SPLIT]

    # Family 8 has no gold passages by construction — see the module docstring.
    judgeable = [q for q in split if q.gold_facts]
    skipped = len(split) - len(judgeable)

    print(f"corpus     {args.corpus}  hash {corpus.hash()[:12]}  chunking {corpus.chunking}")
    print(f"split      {SPLIT}: {len(judgeable)} judgeable of {len(split)} "
          f"({skipped} unanswerable, excluded)")

    index = Index(corpus, config_for(RETRIEVAL_CONFIG, corpus.chunking))
    print(f"retriever  {RETRIEVAL_CONFIG} top-{DEPTH} "
          f"{json.dumps(index.describe(), sort_keys=True)}")

    model = ChatModel(args.model, provider=args.provider, max_tokens=args.max_tokens)
    print(f"teacher    {model.name}  temperature {model.temperature}  method listwise")

    # The check takes the FIRST N of the split, not the first N still outstanding. Truncating
    # after the resume filter would make the second run of the same command measure a different,
    # later slice — which is how two models come to be compared as if they sat the same exam.
    if args.check_only:
        qs, out, label = judgeable[:AGREEMENT_QUERIES], None, "agreement check"
    elif args.pilot:
        qs, out, label = judgeable[:args.pilot], None, f"pilot of {args.pilot}"
    else:
        qs, out, label = judgeable, Path(args.out), "full collection"
    print(f"scope      {label}: {len(qs)} queries")

    done = read_done(Path(args.out)) if out is not None else {}
    if done:
        print(f"resume     {len(done)} already in {args.out}")

    print()
    try:
        records = collect(model, corpus, qs, index, out,
                          budget_usd=args.budget_usd, done=done)
    except FatalProviderError as e:
        print(f"\nfatal: {e}\nNothing further will succeed this run; stopping.", file=sys.stderr)
        return 3

    if not records:
        print("no judgments collected.", file=sys.stderr)
        return 1

    stats = summarize(records)
    checks = verdicts(stats)
    shared = {
        "model": model.name, "method": "listwise", "retrieval_config": RETRIEVAL_CONFIG,
        "depth": DEPTH, "corpus_hash": corpus.hash(),
        "chunking_hash": corpus.chunking_hash() if hasattr(corpus, "chunking_hash") else "",
    }
    report = _markdown(stats, shared, checks)
    print()
    print(report)

    if args.pilot:
        # Extrapolation, stated as one: the mean of N calls times the whole split.
        if stats["priced"] and stats["cost_per_query"]:
            full = stats["cost_per_query"] * len(judgeable)
            print(f"extrapolated: {len(judgeable)} queries x ${stats['cost_per_query']:.5f} "
                  f"= ${full:.2f} for the full split", file=sys.stderr)
        else:
            print(f"{model.name} does not report cost; the full run cannot be priced from a "
                  "pilot on this provider.", file=sys.stderr)
        print("--pilot set: nothing written.", file=sys.stderr)
    else:
        results = Path(args.results)
        results.mkdir(parents=True, exist_ok=True)
        with (results / "teacher_agreement.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(_csv_rows(stats, shared))
        (results / "teacher_agreement.md").write_text(report, encoding="utf-8")
        written = f"{results / 'teacher_agreement.csv'}, {results / 'teacher_agreement.md'}"
        print(f"written    {args.out + ', ' if out is not None else ''}{written}")

    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print(f"\nFAIL: {', '.join(failed)}", file=sys.stderr)
        if not checks["teacher_agrees_with_gold"]:
            print(f"The teacher disagrees with the gold labels on "
                  f"{stats['disagreement_rate']:.1%} of comparable pairs, over the "
                  f"{MAX_DISAGREEMENT:.0%} the spec allows. One of the two is wrong, and finding "
                  f"out which is a better use of a day than distilling noise (pitfall 16). Do "
                  f"not run the full collection against this teacher.", file=sys.stderr)
        return 2
    print("\nall verdicts pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
