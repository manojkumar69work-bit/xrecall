"""Part 6 — distil a cross-encoder from the teacher's listwise judgments.

A 4-6 layer MiniLM-class model (`retrieval.rerank.BASE_CROSS_ENCODER`) trained on
`data/teacher_judgments.jsonl`, reranking the top-50 from the fine-tuned bi-encoder down to
top-10. Evaluated on the ENTITY-DISJOINT test cohort, because evaluating a reranker on the
negatives it trained on is silent and inflates everything (pitfall 3).

WHAT IS IN THIS FILE
--------------------
Two halves. `--pairs-only` turns the judgments into weighted pairs, reports what they contain, and
writes results/rerank_pairs.{csv,md}. Without it the same pairs are built, gated, and trained on
(TRAINING, below), and the winning epoch is promoted to `retrieval.rerank.FT_RERANK_MODEL`, where
`plus_rerank` reads it.

The first half is most of the file on purpose. Every decision in it changes what the model learns,
none of them needs a GPU to test, and all of them produce a plausible number when wrong.

ONE FAMILY IS NOT DISTILLED, AND THE TABLE SAYS SO
--------------------------------------------------
`synthesis` is left out of training (EXCLUDED_FAMILIES). The teacher-agreement gate failed at
0.1055 pooled, and that family carried all of it: 0.4058 disagreement against 0.005-0.078 for every
other family, and a teacher nDCG@10 (0.414) BELOW the retriever it would be teaching (0.427). The
cause is measured — its action-item passages carry no date, the date is on a postmortem header in
another chunk, and every one of the teacher's wrong top-5 picks was an out-of-window incident. A
student trained on those pairs learns to reorder worse than the bi-encoder already does.

Excluded is not the same as hidden. The excluded pairs are a row of their own in the report, the
gate is re-checked on the families that remain, and at evaluation the reranker still reranks
synthesis questions — so the `plus_rerank` synthesis column is a transfer number from a model that
never trained on the family, and `eval/run_eval.py` labels it that way.

THE PAIRS COME FROM THE TEACHER'S ORDER, NOT FROM THE GOLD
----------------------------------------------------------
For each judged query the teacher returned an ordering of the 20 retrieved passages. Every
(higher, lower) pair in that ordering becomes a training pair. The gold set is NOT consulted to
decide which pairs to keep.

That is what makes this distillation, and it has an uncomfortable consequence worth stating
plainly: where the teacher put a non-gold passage above a gold one, the pair is kept and the
model is trained on the teacher's mistake. Filtering those pairs would be very easy, would
improve every number in this file, and would quietly convert a distilled reranker into a
gold-supervised one while the README still called it distilled. It would also make the whole
agreement gate pointless — the gate exists precisely so that gold overrules the teacher ONCE,
before any money is spent, rather than silently on every pair afterwards.

So gold inversions are counted, reported per family, and trained on. If that fraction is high,
the answer is a better teacher, not a filter.

THE WEIGHT IS HOW MUCH SWAPPING THE PAIR WOULD MOVE nDCG@10
-----------------------------------------------------------
An LLM's ordering of 20 passages is not uniformly trustworthy: positions 1-3 are a real judgment,
positions 14-15 are close to arbitrary. Treating all 190 pairs as equally important trains mostly
on the arbitrary part.

Every pair is therefore weighted by `|discount(rank_high) - discount(rank_low)|`, taken from
`metrics.discount` — the same position discount `ndcg_at_k` uses, imported rather than rewritten,
so the loss optimises the quantity the ablation table reports. Two things follow for free:

  - Deep pairs weigh almost nothing. Adjacent pairs run 0.369 at (1,2) down to 0.012 at (9,10).
  - Pairs sitting ENTIRELY below rank 10 weigh exactly zero and are dropped, because they cannot
    move nDCG@10 at all. That removes 45 of the 190 pairs per query and it is a real cutoff, not
    a threshold picked to prune: at depth 20 and k=10, 145 pairs survive and 71% of the total
    weight involves a top-5 rank.

The one surprise is the boundary pair (10,11), which weighs 0.289 — more than (2,3) at 0.131.
That is correct and it is the reranker's actual job: swapping those two decides whether a passage
is inside the measured window at all.

LambdaRank's weight is |Δdiscount| times |gain_high - gain_low|. A listwise ordering carries no
graded gain, so that factor is 1 for every pair by construction. Which is the cost of having
chosen listwise collection, and it is recorded here rather than left as a gap in the maths.

WHAT IS DROPPED, AND COUNTED
----------------------------
  - Malformed judgments (`ranked: null`). The collector records the model's failure to produce an
    ordering rather than raising; a record with no ordering has no pairs in it.
  - Duplicate question ids. The judgment file is append-only and resume-keyed, so a re-run should
    never produce two records for one query — but if it did, the later record wins and the count
    is reported, exactly as `collect_judgments.read_done` resolves it.
  - Pairs of passages whose text is IDENTICAL after whitespace normalisation. This corpus restates
    boilerplate across sibling runbooks on purpose, and at the frozen chunking 9 groups (18
    passages) come out byte-identical. Asking a cross-encoder to score the same string differently
    for the same query is not a hard example, it is an unsatisfiable constraint, and its gradient
    is noise pointed at whichever id the teacher happened to see first.
  - Pairs below the metric, as above.

Every one of those is a line in the report. A pipeline that drops rows without saying how many is
indistinguishable from one that had fewer rows to begin with.

THE HOLDOUT IS A WHOLE TEAM, NOT A SAMPLE OF QUESTIONS
------------------------------------------------------
A holdout of PAIRS would put pairs from the same query on both sides of the split — the same 20
passages, the same ordering — and the pairwise accuracy it reported would be near-perfect and
meaningless. A holdout of QUESTIONS has the same flaw one level up, and it was measured rather than
argued: the first full epoch scored 0.77 holdout fidelity against a 0.60 floor while dev nDCG@10
fell from 0.604 to 0.087. Held-out questions about the same services rank the same passages, so a
student that memorised which passages the teacher likes — and ignored the query — passed.

So the holdout is every question about one team of the train cohort (HOLDOUT_TEAMS of them, chosen
by sha256 of the team name so the choice is stable and not picked by hand). A question that spans a
held team and a training team belongs to neither side: it would share entities with both. Those are
dropped from both and counted in the report.

What the holdout measures is still DISTILLATION FIDELITY — does the student reproduce the teacher's
ordering on queries it did not train on — now on services it has not seen. Generalisation is dev
nDCG@10 on the entity-disjoint cohort, through `eval.run_eval.evaluate`, and that is what promotes a
checkpoint. Both go in the report because they answer different questions and either one alone is
misleading.

THE STUDENT MUST READ THE QUERY
-------------------------------
Every teacher pair compares two passages under ONE query. A score that depends on the passage alone
can satisfy all of them, and the bare backbone with ~400 queries takes that shortcut: epoch 1's
scores over a dev query's top-50 correlated at 0.994 with its scores for the same passages under a
random other query. Nothing in the teacher pairs penalises that.

Two things follow. Training adds CROSS-QUERY NEGATIVES: for each query, CROSS_QUERY_NEGATIVES
passages that the teacher put in the top CROSS_QUERY_TOP of some OTHER query, ranked below this
query's own teacher top-CROSS_QUERY_TOP. A passage the teacher liked elsewhere is exactly what a
passage prior scores high, so these pairs are unsatisfiable without the query. A candidate is
excluded if it is anywhere in this query's own retrieved 20 — the retriever, not the gold, decides
what counts as foreign — so no gold label enters and the reranker stays distilled. Each pair is
weighted as the swap of rank r with a passage outside the window, `swap_weight(r, NDCG_K + 1)`: the
foreign passage was not retrieved for this query, so the same weighting scheme prices it.

And every epoch measures QUERY BLINDNESS on the holdout: the mean correlation between a query's
passage scores and the scores of the same passages under another holdout query. Above
MAX_QUERY_BLINDNESS an epoch cannot be promoted, whatever its dev score.

THE NUMBER THAT SAYS WHETHER ANY OF THIS CAN WORK
-------------------------------------------------
`reordering_weight_fraction`: the share of pair weight where the teacher disagreed with the
retriever's own order. If the teacher merely re-emitted the ranking it was shown, then every pair
agrees with the bi-encoder, the best possible student reproduces the bi-encoder, and `plus_rerank`
is guaranteed to be a flat row in the ablation table — before a single step of training. The
collector already gates on whole-list echoing; this is the same question asked of the pairs that
will actually carry gradient, which is where it matters.

TRAINING
--------
RankNet, weighted: for each pair, `w * softplus(s_low - s_high)`, i.e. `-w * log sigmoid(s_high -
s_low)`, summed over the batch and divided by the batch's total weight. Divided by weight rather
than by pair count for the reason the weights exist: a step full of deep pairs should move the
model as little as those pairs could move nDCG@10.

A step is QUERIES_PER_STEP whole queries, not a sample of pairs. Each query's 20 passages and its
cross-query negatives are scored once and all of its pairs read their scores from that one forward
pass — 28 sequences buy ~170 pairs, where pair-sampled batches would spend two sequences on every
pair.

The base is `retrieval.rerank.BASE_CROSS_ENCODER`, a bare backbone; its single-logit head starts
random, seeded. Every epoch is checkpointed, scored on DEV through `eval.run_eval.evaluate` (the
promotion signal — the only number with entity-disjoint queries) and on the question-level holdout
(distillation fidelity), and journalled. The holdout's floor is printed beside it: a student that
simply reproduced the retriever's order would agree with the teacher on `1 - reordering` of the
weight, and a student below that line has learned less than nothing.

The judgments were collected over `dense_ft`'s top-20, and `plus_rerank` reranks the fine-tuned
HYBRID's top-50. That is the cumulative ladder, not an accident: the reranker is trained on the
candidates the teacher saw and applied to the candidates the system produces. The two overlap
heavily but not entirely, and the dev score — which is measured on the second — is what promotes.

Resumable per epoch, like the bi-encoder trainer and through the same journal helpers: weights,
optimizer, scheduler and RNG are saved after every epoch, `--stop-after N` ends a session after N
trained epochs, and `--gentle` paces the loop for a laptop that heat-soaks.

Usage
-----
python -m scripts.train_reranker --pairs-only
python -m scripts.train_reranker --pairs-only --judgments data/teacher_judgments.jsonl
python -u -m scripts.train_reranker --gentle --stop-after 1     # one epoch, then resume
python -m scripts.train_reranker --limit 40 --epochs 1          # smoke run; promotes nothing
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.rerank import BASE_CROSS_ENCODER, FT_RERANK_MODEL, MAX_LENGTH
from xrecall_bench import graph, metrics, questions
from xrecall_bench.corpus import Corpus

JUDGMENTS_PATH = "data/teacher_judgments.jsonl"

# The metric the pair weights are aligned to, and the one the ablation table reports.
NDCG_K = 10

# Selection happens on dev, once, and never on test (pitfall 13). Same constants as the
# bi-encoder trainer, for the same reason.
SELECTION_SPLIT = "dev"
SELECTION_METRIC = "ndcg@10"

# Distillation-fidelity holdout: whole teams of the train cohort (module docstring). One of seven
# is ~11% of the judged queries. Small on purpose: it is a diagnostic, not the promotion signal,
# and every query spent on it is a query the student does not see.
HOLDOUT_TEAMS = 1

# ── the gates ───────────────────────────────────────────────────────────────────────────────────
# Fewer training queries than this and the pairs are a smoke test rather than a training set —
# the count is what the loss sees varied instances of, and 145 pairs from one query are 145 views
# of a single ordering.
MIN_TRAIN_QUERIES = 200

# A judgment file where more than this fraction failed to parse says the prompt or the model is
# wrong, and the surviving records are a biased sample of the easy queries.
MAX_MALFORMED_RATE = 0.05

# The floor on reordering weight. This one is a judgment call and is labelled as such in the
# report: there is no principled value, only the observation that at 0.0 the ceiling on
# `plus_rerank` is provably a flat row, and that a teacher agreeing with the retriever on ~90% of
# the weight leaves very little for a distilled student to recover.
MIN_REORDERING_WEIGHT_FRACTION = 0.15

# ── what is distilled ───────────────────────────────────────────────────────────────────────────
# See ONE FAMILY IS NOT DISTILLED in the module docstring. A tuple, not a flag default someone can
# drop on the command line: changing it changes what `plus_rerank` means, and that belongs in a
# diff with a reason, not in a shell history.
EXCLUDED_FAMILIES = ("synthesis",)

# The collector's per-family agreement, re-read here so the gate is re-checked on exactly the
# families that train. The threshold is the collector's own constant, imported where it is used.
AGREEMENT_PATH = "results/teacher_agreement.csv"

# ── the loop ────────────────────────────────────────────────────────────────────────────────────
EPOCHS = 3
LEARNING_RATE = 3e-5        # a fresh head on a pretrained encoder; the usual 2e-5..5e-5 band
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
QUERIES_PER_STEP = 4        # x (20 passages + 8 negatives), one query per forward pass

# Cross-query negatives (THE STUDENT MUST READ THE QUERY). Top 3 because that is where the teacher's
# ordering is a real judgment; 8 negatives against each puts the cross-query pairs at roughly a
# quarter of a query's pair weight — enough to be unsatisfiable by a passage prior, not so much
# that they drown the teacher's ordering.
CROSS_QUERY_TOP = 3
CROSS_QUERY_NEGATIVES = 8

# The query-blindness gate. A judgment call, labelled as one: a score that ignores the query
# correlates at ~1.0 (0.994 measured), and the gate only has to tell that apart from a model that
# reads the query, not grade how well it reads it.
MAX_QUERY_BLINDNESS = 0.9

EPOCH_DIR = "checkpoints/reranker-epochs"
JOURNAL_NAME = "journal.jsonl"
STATE_NAME = "state.pt"


class JudgmentDrift(RuntimeError):
    """The judgments were collected against a different corpus, questions or chunking.

    Raised rather than skipped. The judgment file stores question ids and passage ids, both of
    which are only meaningful against the corpus that produced them; a regenerated corpus, a
    different seed or a re-chunked layout renumbers them. Skipping the records that no longer
    resolve would train on whatever fraction happened to survive and report a query count that
    looked merely disappointing.
    """


@dataclass(frozen=True)
class RankPair:
    """One (higher, lower) pair from the teacher's ordering, with its weight and its provenance.

    `reorders_retriever` and `inverts_gold` are carried per pair rather than recomputed at report
    time so that the training set and the report are describing the same objects — and so a later
    experiment can slice the loss by them without re-deriving anything.
    """

    question_id: str
    family: str
    query: str
    high: str                 # passage id the teacher ranked above
    low: str                  # ... and below
    rank_high: int            # 1-based, in the teacher's ordering
    rank_low: int
    weight: float
    reorders_retriever: bool  # the retriever had these two the other way round
    inverts_gold: bool        # the teacher put a non-gold passage above a gold one
    teams: tuple[str, ...] = ()   # the question's teams, which is what the holdout splits on


def swap_weight(rank_high: int, rank_low: int, k: int = NDCG_K) -> float:
    """How much nDCG@k would move if these two positions were swapped.

    One line, and it is the whole weighting scheme. `metrics.discount` is imported for it so that
    this file has no discount of its own — see that function's docstring.
    """
    return abs(metrics.discount(rank_high, k) - metrics.discount(rank_low, k))


def _normalized(text: str) -> str:
    """Whitespace-collapsed text, for the identical-passage check only.

    Deliberately not a fuzzy match. Near-duplicate passages are the point of family 2 and the
    hardest thing the reranker has to do — a similarity threshold here would delete exactly the
    pairs worth training on. Only genuinely identical strings are unsatisfiable.
    """
    return " ".join(text.split())


def load_judgments(path: str | Path) -> tuple[list[dict], dict]:
    """Read the judgment file, keeping the well-formed records. Returns (records, counts)."""
    stats = Counter()
    latest: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        stats["records"] += 1
        if record.get("method") != "listwise":
            # A pointwise collection needs a different pair builder — grades, a threshold, and an
            # argument for the threshold. Reading it with this one would silently treat the
            # grades' order as an ordering.
            raise ValueError(
                f"{path} contains a {record.get('method')!r} judgment for "
                f"{record.get('question_id')!r}; this builder reads listwise orderings only."
            )
        if record["question_id"] in latest:
            stats["duplicate_question_ids"] += 1
        if record.get("ranked") is None:
            stats["malformed"] += 1
            latest.pop(record["question_id"], None)
            continue
        latest[record["question_id"]] = record
    stats["usable"] = len(latest)
    return list(latest.values()), dict(stats)


def teams_of(question) -> tuple[str, ...]:
    """The question's teams, read off its entity ids the way `questions._cohort_from_ids` reads
    its cohort — a service id is `{team}-{suffix}` by construction."""
    return tuple(sorted({e.split("-", 1)[0] for e in question.entity_ids
                         if e.split("-", 1)[0] in graph.TEAM_SPLITS}))


def pairs_for(record: dict, *, query: str, text_of, gold: set[str],
              teams: tuple[str, ...] = ()) -> tuple[list[RankPair], Counter]:
    """Every weighted pair in one judgment. Returns (pairs, drop counts)."""
    ranked: list[str] = record["ranked"]
    retriever_rank = {pid: i for i, pid in enumerate(record["retrieved"])}
    drops: Counter = Counter()
    pairs: list[RankPair] = []

    for i, j in itertools.combinations(range(len(ranked)), 2):
        high, low = ranked[i], ranked[j]
        weight = swap_weight(i + 1, j + 1)
        if weight == 0.0:
            drops["below_the_metric"] += 1
            continue
        if _normalized(text_of(high)) == _normalized(text_of(low)):
            drops["identical_text"] += 1
            continue
        # A pid the retriever never returned cannot be compared to its order. It also cannot
        # happen — `ranked` is a permutation of `presented`, which is a permutation of
        # `retrieved` — so a KeyError here would be a collector bug and should be loud.
        pairs.append(RankPair(
            question_id=record["question_id"],
            family=record["family"],
            query=query,
            high=high,
            low=low,
            rank_high=i + 1,
            rank_low=j + 1,
            weight=weight,
            reorders_retriever=retriever_rank[high] > retriever_rank[low],
            inverts_gold=(high not in gold and low in gold),
            teams=teams,
        ))
    return pairs, drops


def build_pairs(records: list[dict], corpus, by_id: dict) -> tuple[list[RankPair], dict]:
    """Turn every judgment into weighted pairs, against the corpus that produced them."""
    missing_questions = sorted({r["question_id"] for r in records if r["question_id"] not in by_id})
    if missing_questions:
        raise JudgmentDrift(
            f"{len(missing_questions)} of {len(records)} judgments name questions this corpus and "
            f"seed do not generate (first: {missing_questions[0]}). The judgments were collected "
            f"against a different corpus, a different seed or a different chunking. Re-run "
            f"`make judgments` against this corpus, or score the one they were collected on."
        )

    drops: Counter = Counter()
    pairs: list[RankPair] = []
    depths: Counter = Counter()
    for record in records:
        question = by_id[record["question_id"]]
        unknown = [pid for pid in record["ranked"] if pid not in corpus.passages]
        if unknown:
            raise JudgmentDrift(
                f"judgment {record['question_id']} ranks {len(unknown)} passage ids this corpus "
                f"does not contain (first: {unknown[0]}). Passage ids are a function of the "
                f"chunking; these judgments belong to a different layout."
            )
        depths[len(record["ranked"])] += 1
        got, dropped = pairs_for(
            record,
            query=question.text,
            text_of=lambda pid: corpus.passages[pid].text,
            gold=corpus.relevant_passages(question),
            teams=teams_of(question),
        )
        pairs.extend(got)
        drops.update(dropped)
    return pairs, {"drops": dict(drops), "depths": dict(depths)}


def _bucket(question_id: str, seed: int) -> float:
    """Stable [0, 1) bucket for a question id. sha256, not `hash` — see the module docstring."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def holdout_teams(pairs: list[RankPair], *, n: int = HOLDOUT_TEAMS, seed: int = 1) -> set[str]:
    """The `n` teams with the lowest sha256 bucket among the teams the pairs mention."""
    teams = sorted({t for p in pairs for t in p.teams})
    return set(sorted(teams, key=lambda t: _bucket(t, seed))[:n])


def holdout_split(pairs: list[RankPair], *, n: int = HOLDOUT_TEAMS,
                  seed: int = 1) -> tuple[list[RankPair], list[RankPair]]:
    """Split by team, never by question or pair. Returns (train, holdout).

    A question is held out when every team it names is held; it trains when none is; a question
    naming both kinds is in neither (`straddling`). A question naming no team cannot share an
    entity with anything, so it trains.
    """
    held = holdout_teams(pairs, n=n, seed=seed)
    train = [p for p in pairs if not held & set(p.teams)]
    holdout = [p for p in pairs if p.teams and set(p.teams) <= held]
    if {t for p in train for t in p.teams} & {t for p in holdout for t in p.teams}:
        # Unreachable by construction; asserted because the whole holdout is worthless if it
        # ever stops being true, and nothing downstream would notice.
        raise RuntimeError("holdout shares a team with training")
    return train, holdout


def straddling(pairs: list[RankPair], *, n: int = HOLDOUT_TEAMS, seed: int = 1) -> int:
    """Questions dropped from both sides of the holdout because they name a held team and another."""
    held = holdout_teams(pairs, n=n, seed=seed)
    return len({p.question_id for p in pairs
                if held & set(p.teams) and not set(p.teams) <= held})


def _slice(pairs: list[RankPair]) -> dict:
    """The stats that describe one set of pairs. Weighted and unweighted, always both.

    Unweighted answers "how many pairs look like this", weighted answers "how much gradient does
    that account for" — and with weights spanning 0.004 to 1.0 they can differ by a lot. Quoting
    only the first would describe a training set the loss does not see.
    """
    if not pairs:
        return {"pairs": 0, "queries": 0, "weight": 0.0, "reordering": 0.0,
                "reordering_weight_fraction": 0.0, "gold_inversion": 0.0,
                "gold_inversion_weight_fraction": 0.0, "pairs_per_query": 0.0}
    total = sum(p.weight for p in pairs)
    reordering = sum(p.weight for p in pairs if p.reorders_retriever)
    inverting = sum(p.weight for p in pairs if p.inverts_gold)
    per_query = Counter(p.question_id for p in pairs)
    return {
        "pairs": len(pairs),
        "queries": len(per_query),
        "weight": round(total, 3),
        "reordering": round(sum(p.reorders_retriever for p in pairs) / len(pairs), 4),
        "reordering_weight_fraction": round(reordering / total, 4) if total else 0.0,
        "gold_inversion": round(sum(p.inverts_gold for p in pairs) / len(pairs), 4),
        "gold_inversion_weight_fraction": round(inverting / total, 4) if total else 0.0,
        "pairs_per_query": round(statistics.fmean(per_query.values()), 1),
    }


def exclude_families(pairs: list[RankPair],
                     families: tuple[str, ...]) -> tuple[list[RankPair], list[RankPair]]:
    """(kept, excluded). Whole families only — never pairs within one, which would be a filter."""
    kept = [p for p in pairs if p.family not in families]
    return kept, [p for p in pairs if p.family in families]


def summarize(records: list[dict], pairs: list[RankPair], load_stats: dict,
              build_stats: dict, *, seed: int = 1, exclude: tuple[str, ...] = ()) -> dict:
    """Everything the report and the gates need, computed once.

    `all` and the per-family rows describe every pair the judgments produced; `train` and
    `holdout` describe what the loop actually sees, after `exclude`; `excluded` is the difference.
    """
    kept, excluded = exclude_families(pairs, exclude)
    train, holdout = holdout_split(kept, seed=seed)
    by_family: dict[str, list[RankPair]] = defaultdict(list)
    for pair in pairs:
        by_family[pair.family].append(pair)

    considered = load_stats.get("records", 0)
    return {
        **load_stats,
        "malformed_rate": (round(load_stats.get("malformed", 0) / considered, 4)
                           if considered else 0.0),
        "echoed_retriever_order": sum(bool(r.get("echoed_retriever_order")) for r in records),
        "drops": build_stats["drops"],
        "depths": build_stats["depths"],
        "all": _slice(pairs),
        "train": _slice(train),
        "holdout": _slice(holdout),
        "excluded": _slice(excluded),
        "excluded_families": list(exclude),
        "holdout_teams": sorted(holdout_teams(kept, seed=seed)),
        "straddling_queries": straddling(kept, seed=seed),
        "families": {family: _slice(rows) for family, rows in sorted(by_family.items())},
    }


def verdicts(stats: dict) -> dict[str, bool]:
    """The gates. Named as claims, so a False reads as the claim being false."""
    return {
        "enough_training_queries": stats["train"]["queries"] >= MIN_TRAIN_QUERIES,
        "judgments_mostly_parsed": stats["malformed_rate"] <= MAX_MALFORMED_RATE,
        "pairs_reorder_the_retriever":
            stats["all"]["reordering_weight_fraction"] >= MIN_REORDERING_WEIGHT_FRACTION,
        "holdout_is_populated": stats["holdout"]["queries"] > 0,
    }


CSV_COLUMNS = (
    "scope", "pairs", "queries", "pairs_per_query", "weight", "reordering",
    "reordering_weight_fraction", "gold_inversion", "gold_inversion_weight_fraction",
)


def _csv_rows(stats: dict) -> list[dict]:
    scopes = ("all", "train", "holdout") + (("excluded",) if stats.get("excluded_families")
                                             else ())
    rows = [{"scope": scope, **stats[scope]} for scope in scopes]
    rows += [{"scope": f"family:{family}", **slice_}
             for family, slice_ in stats["families"].items()]
    return rows


def _markdown(stats: dict, shared: dict, checks: dict[str, bool]) -> str:
    out = ["# Reranker training pairs", ""]
    out.append(f"- judgments: `{shared['judgments']}`, {stats.get('records', 0)} records, "
               f"{stats.get('usable', 0)} usable")
    out.append(f"- corpus `{shared['corpus_hash'][:12]}` chunking `{shared['chunking']}`")
    out.append(f"- malformed: {stats.get('malformed', 0)} ({stats['malformed_rate']:.1%}), "
               f"duplicate ids: {stats.get('duplicate_question_ids', 0)}, "
               f"whole-list echoes of the retriever: {stats['echoed_retriever_order']}")
    out.append(f"- retrieved depths seen: {stats['depths']}")
    out.append(f"- pairs dropped: {stats['drops'] or 'none'} "
               f"(`below_the_metric` = both ranks past {NDCG_K}, so nDCG@{NDCG_K} cannot move)")
    if stats.get("excluded_families"):
        out.append(f"- excluded from training, whole families: "
                   f"{', '.join(stats['excluded_families'])} — {stats['excluded']['pairs']} pairs "
                   f"over {stats['excluded']['queries']} queries. `train` and `holdout` are "
                   f"after the exclusion; `all` and the family rows are before it.")
    out.append(f"- holdout: every question about team(s) {', '.join(stats['holdout_teams'])}; "
               f"{stats['straddling_queries']} questions naming a held team and a training team "
               f"are in neither `train` nor `holdout`")
    out.append("")
    out.append("| scope | pairs | queries | pairs/query | weight | reorders retriever "
               "(count / weight) | inverts gold (count / weight) |")
    out.append("|---|---|---|---|---|---|---|")
    for row in _csv_rows(stats):
        out.append(
            f"| {row['scope']} | {row['pairs']} | {row['queries']} | {row['pairs_per_query']} | "
            f"{row['weight']} | {row['reordering']:.1%} / {row['reordering_weight_fraction']:.1%} "
            f"| {row['gold_inversion']:.1%} / {row['gold_inversion_weight_fraction']:.1%} |"
        )
    out.append("")
    out.append("Gold inversions are trained on, not filtered — see the module docstring. The "
               "reordering floor is a judgment call, not a derived threshold; at 0.0 the ceiling "
               "on `plus_rerank` is provably a flat ablation row.")
    out.append("")
    for name, ok in checks.items():
        out.append(f"- {'PASS' if ok else 'FAIL'}  {name}")
    return "\n".join(out)


# ── the training loop ───────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class QueryGroup:
    """One judged query as the loss sees it: its passages, scored once, and its pairs as indices."""

    question_id: str
    family: str
    query: str
    pids: tuple[str, ...]
    hi: tuple[int, ...]
    lo: tuple[int, ...]
    weight: tuple[float, ...]
    # The teacher's top CROSS_QUERY_TOP, best first: indices into `pids`, and their teacher ranks.
    top: tuple[int, ...] = ()
    top_ranks: tuple[int, ...] = ()


def group_by_query(pairs: list[RankPair], *, top: int = CROSS_QUERY_TOP) -> list[QueryGroup]:
    """Pairs regrouped by question, passages in sorted-id order. Sorted for determinism: the order
    a set iterates in is not part of the experiment and must not leak into the batches."""
    by_q: dict[str, list[RankPair]] = defaultdict(list)
    for pair in pairs:
        by_q[pair.question_id].append(pair)
    groups = []
    for qid in sorted(by_q):
        rows = by_q[qid]
        pids = tuple(sorted({p.high for p in rows} | {p.low for p in rows}))
        at = {pid: i for i, pid in enumerate(pids)}
        rank = {**{p.low: p.rank_low for p in rows}, **{p.high: p.rank_high for p in rows}}
        best = sorted((r, pid) for pid, r in rank.items() if r <= top)
        groups.append(QueryGroup(
            question_id=qid, family=rows[0].family, query=rows[0].query, pids=pids,
            hi=tuple(at[p.high] for p in rows), lo=tuple(at[p.low] for p in rows),
            weight=tuple(p.weight for p in rows),
            top=tuple(at[pid] for _, pid in best), top_ranks=tuple(r for r, _ in best),
        ))
    return groups


def cross_query_negatives(groups: list[QueryGroup], *, per_query: int = CROSS_QUERY_NEGATIVES,
                          seed: int, epoch: int) -> dict[str, tuple[str, ...]]:
    """{question id: passages the teacher put in ANOTHER query's top, none retrieved for this one}.

    The pool is every group's teacher top; a candidate is dropped if it is among this query's own
    judged passages, which is the retriever's say-so and not the gold's (module docstring). Drawn
    per epoch from a string seed, so a resumed epoch draws the same negatives.
    """
    pool = sorted({g.pids[i] for g in groups for i in g.top})
    out = {}
    for g in groups:
        own = set(g.pids)
        candidates = [pid for pid in pool if pid not in own]
        rng = random.Random(f"xq|{seed}|{epoch}|{g.question_id}")
        out[g.question_id] = tuple(rng.sample(candidates, min(per_query, len(candidates))))
    return out


def cross_pairs(group: QueryGroup, n_negatives: int,
                k: int = NDCG_K) -> tuple[list[int], list[int], list[float]]:
    """(hi, lo, weight) for the cross-query pairs, as indices into `group.pids` followed by the
    negatives. Every teacher-top passage ranks above every negative, weighted as a swap with a
    passage outside the window."""
    hi, lo, weight = [], [], []
    for at, rank in zip(group.top, group.top_ranks):
        for n in range(n_negatives):
            hi.append(at)
            lo.append(len(group.pids) + n)
            weight.append(swap_weight(rank, k + 1))
    return hi, lo, weight


def query_blindness(own: list[list[float]], other: list[list[float]]) -> float | None:
    """Mean correlation between each query's passage scores and the same passages' scores under
    another query. ~1.0 is a model that ignores the query. A list with no variance under either
    query counts as 1.0 — a constant score is as blind as a score can be."""
    if not own:
        return None
    corrs = []
    for a, b in zip(own, other):
        try:
            corrs.append(statistics.correlation(a, b))
        except statistics.StatisticsError:
            corrs.append(1.0)
    return round(statistics.fmean(corrs), 4)


def step_batches(groups: list[QueryGroup], per_step: int, *, seed: int,
                 epoch: int) -> list[list[QueryGroup]]:
    """The epoch's steps. Shuffled from a string seed, so a resumed epoch walks the same order."""
    order = list(groups)
    random.Random(f"rerank|{seed}|{epoch}").shuffle(order)
    return [order[i:i + per_step] for i in range(0, len(order), per_step)]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup to 1, then linear decay to 0 at `total`. `step` counts from 0."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def weighted_ranknet(scores, hi, lo, weight):
    """`sum(w * softplus(s_lo - s_hi)) / sum(w)` — see TRAINING in the module docstring."""
    import torch.nn.functional as F

    return (weight * F.softplus(scores[lo] - scores[hi])).sum() / weight.sum()


def fidelity(score_of, pairs: list[RankPair]) -> dict:
    """How often the student orders a pair the way the teacher did, weighted and not.

    A tie is half a pair, not a loss and not a win: a constant scorer must come out at exactly 0.5,
    or a model that has learned nothing reads as having learned something.
    """
    if not pairs:
        return {"weighted": None, "unweighted": None}

    def agree(p):
        a, b = score_of(p.question_id, p.high), score_of(p.question_id, p.low)
        return 1.0 if a > b else 0.5 if a == b else 0.0

    hits = [agree(p) for p in pairs]
    total = sum(p.weight for p in pairs)
    return {"weighted": round(sum(h * p.weight for h, p in zip(hits, pairs)) / total, 4),
            "unweighted": round(statistics.fmean(hits), 4)}


def retriever_floor(pairs: list[RankPair]) -> float | None:
    """The fidelity of a student that reproduces the retriever's order and learns nothing else."""
    total = sum(p.weight for p in pairs)
    if not total:
        return None
    return round(sum(p.weight for p in pairs if not p.reorders_retriever) / total, 4)


def read_agreement(path: str | Path) -> dict[str, float]:
    """Per-family disagreement from the collector's gate file."""
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return {row["family"]: float(row["disagreement"]) for row in csv.DictReader(fh)
                if row.get("scope") == "family" and row.get("disagreement")}


def agreement_verdicts(disagreement: dict[str, float], families: list[str],
                       threshold: float) -> dict[str, bool]:
    """Each family that trains must pass the collector's gate on its own.

    Per family and not pooled: a pooled rate is how one family at 40% hid inside a 10.55% total,
    and pooling the remainder would invite the same thing in the other direction. A family with
    no agreement row fails — it was never checked.
    """
    return {f: (f in disagreement and disagreement[f] <= threshold) for f in sorted(families)}


def _fingerprint(*, corpus_hash: str, chunking_hash: str, judgments: Path, seed: int,
                 epochs: int, lr: float, per_step: int, limit: int | None) -> str:
    """Identity of the experiment a journal row belongs to — this file's source included, as in
    the bi-encoder trainer, so an edited loss can never be resumed into an old run."""
    here = Path(__file__)
    payload = {
        "corpus_hash": corpus_hash, "chunking_hash": chunking_hash,
        "judgments": hashlib.sha256(judgments.read_bytes()).hexdigest(),
        "seed": seed, "epochs": epochs, "lr": lr, "per_step": per_step, "limit": limit,
        "excluded": list(EXCLUDED_FAMILIES), "base": BASE_CROSS_ENCODER,
        "source": hashlib.sha256(here.read_bytes()).hexdigest(),
        "rerank_source": hashlib.sha256(
            (here.resolve().parents[1] / "retrieval" / "rerank.py").read_bytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _score_groups(model, tok, groups: list[QueryGroup], text_of, device: str) -> dict:
    """{(question id, passage id): logit} for every passage in `groups`, through `score_pairs`."""
    import torch

    from retrieval.rerank import score_pairs

    model.eval()
    out = {}
    with torch.inference_mode():
        for g in groups:
            logits = score_pairs(model, tok, [g.query] * len(g.pids),
                                 [text_of(pid) for pid in g.pids], device=device)
            out.update({(g.question_id, pid): s for pid, s in zip(g.pids, logits.cpu().tolist())})
    return out


def _blindness(model, tok, groups: list[QueryGroup], scored: dict, text_of, device: str):
    """`query_blindness` on `groups`: each group's passages re-scored under the next group's query."""
    import torch

    from retrieval.rerank import score_pairs

    model.eval()
    own, other = [], []
    with torch.inference_mode():
        for i, g in enumerate(groups):
            partner = groups[(i + 1) % len(groups)]
            if partner.query == g.query:
                continue
            logits = score_pairs(model, tok, [partner.query] * len(g.pids),
                                 [text_of(pid) for pid in g.pids], device=device)
            own.append([scored[(g.question_id, pid)] for pid in g.pids])
            other.append(logits.cpu().tolist())
    return query_blindness(own, other)


def _replace_dir(src: Path, dst: Path) -> None:
    """Move `src` to `dst`, removing whatever was there. `src` is complete before this is called,
    so a crash mid-write leaves a stray `.tmp` behind and never a half-written `dst`."""
    if dst.exists():
        shutil.rmtree(dst)
    src.rename(dst)


def _save_epoch(model, tok, path: Path, meta: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    (tmp / "xrecall_rerank.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _replace_dir(tmp, path)


def train(corpus, dev_qs, *, train_pairs: list[RankPair], holdout_pairs: list[RankPair],
          device: str, seed: int, epochs: int, lr: float, per_step: int, epoch_dir: Path,
          fingerprint: str, throttle: float, cooldown: float, stop_after: int | None,
          base_dev: dict) -> list[dict]:
    """Train, scoring every epoch. Returns the journalled epochs, resumed ones included."""
    import gc

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from eval.run_eval import evaluate
    from retrieval.rerank import score_pairs
    from scripts.train_embed import (
        _empty_cache,
        _journal_append,
        _journal_read,
        _Progress,
        _rng_restore,
        _rng_snapshot,
    )

    def text_of(pid):
        return corpus.passages[pid].text

    journal = epoch_dir / JOURNAL_NAME
    state_path = epoch_dir / STATE_NAME
    # `batch_size` is the key the shared journal reader groups by; here it is queries per step.
    done = _journal_read(journal, fingerprint).get(per_step, [])[:epochs]
    for record in done:
        record["resumed"] = True
    state = None
    if done and len(done) < epochs:
        state = (torch.load(state_path, map_location="cpu", weights_only=False)
                 if state_path.exists() else None)
        if not state or state.get("epoch") != len(done) or state.get("fingerprint") != fingerprint:
            print(f"   journal has epochs 1-{len(done)} but {state_path} does not match them, so "
                  "they are retrained: weights without their optimizer state are a different run.")
            done, state = [], None
    if len(done) >= epochs:
        return done

    groups = group_by_query(train_pairs)
    holdout_groups = group_by_query(holdout_pairs)
    steps_per_epoch = len(step_batches(groups, per_step, seed=seed, epoch=1))
    total_steps = steps_per_epoch * epochs
    warmup = int(WARMUP_RATIO * total_steps)

    torch.manual_seed(seed)
    init_from = done[-1]["checkpoint"] if done else BASE_CROSS_ENCODER
    tok = AutoTokenizer.from_pretrained(init_from)
    # num_labels=1 on the bare backbone adds the head, randomly initialised under the seed above.
    model = AutoModelForSequenceClassification.from_pretrained(init_from, num_labels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: lr_factor(step, total_steps, warmup))
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        _rng_restore(state["rng"])
        print(f"   resuming at epoch {len(done) + 1} from {init_from}")

    records = list(done)
    for epoch in range(len(done) + 1, epochs + 1):
        trained = epoch - len(done) - 1          # epochs trained by THIS session so far
        if stop_after is not None and trained >= stop_after:
            print(f"   stopped after {trained} epoch(s) (--stop-after); the next run resumes at "
                  f"epoch {epoch}")
            break
        model.train()
        batches = step_batches(groups, per_step, seed=seed, epoch=epoch)
        negatives = cross_query_negatives(groups, seed=seed, epoch=epoch)
        progress = _Progress(f"epoch {epoch}/{epochs}", len(batches))
        started, losses = time.time(), []
        for i, batch in enumerate(batches, start=1):
            t0 = time.time()
            # One forward and backward pass per query, gradients accumulated over the step. No pair
            # crosses two queries, so scaling each query's loss by its share of the step's weight
            # gives exactly the gradient of `weighted_ranknet` over the whole step — at a quarter
            # of the activations. The whole-step pass (112 sequences) ran the MPS pool out at 17.1
            # of 20.1 GiB mid-epoch.
            parts = []
            for g in batch:
                foreign = negatives[g.question_id]
                x_hi, x_lo, x_weight = cross_pairs(g, len(foreign))
                parts.append((g, foreign, g.hi + tuple(x_hi), g.lo + tuple(x_lo),
                              list(g.weight) + x_weight))
            step_weight = sum(sum(w) for *_, w in parts)
            loss_value = 0.0
            for g, foreign, hi, lo, weight in parts:
                texts = [text_of(pid) for pid in g.pids + foreign]
                scores = score_pairs(model, tok, [g.query] * len(texts), texts, device=device,
                                     batch_size=len(texts))
                loss = weighted_ranknet(scores, torch.tensor(hi, device=device),
                                        torch.tensor(lo, device=device),
                                        torch.tensor(weight, device=device, dtype=torch.float32))
                loss = loss * (sum(weight) / step_weight)
                loss.backward()
                loss_value += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            _empty_cache(device)
            losses.append(loss_value)
            progress.update(i, statistics.fmean(losses[-20:]))
            if throttle:
                time.sleep(throttle * (time.time() - t0))
        progress.draw()
        train_seconds = time.time() - started

        path = epoch_dir / f"e{epoch}"
        _save_epoch(model, tok, path, {"epoch": epoch, "fingerprint": fingerprint,
                                       "base": BASE_CROSS_ENCODER,
                                       "excluded_families": list(EXCLUDED_FAMILIES)})
        held = _score_groups(model, tok, holdout_groups, text_of, device)
        holdout = fidelity(lambda q, p, scores=held: scores[(q, p)], holdout_pairs)
        blindness = _blindness(model, tok, holdout_groups, held, text_of, device)
        _empty_cache(device)
        dev, described = evaluate(corpus, dev_qs, "plus_rerank", rerank_model=str(path))
        # evaluate() loaded a second copy of the reranker and the bi-encoder onto the device. Freed
        # here, or the next epoch's first backward pass is where the MPS pool runs out (it did, at
        # 17.1 of 20.1 GiB, on the first full run).
        gc.collect()
        _empty_cache(device)
        record = {
            "batch_size": per_step, "epoch": epoch, "checkpoint": str(path),
            "train_loss": round(statistics.fmean(losses), 5) if losses else None,
            "holdout_fidelity": holdout["weighted"],
            "holdout_fidelity_unweighted": holdout["unweighted"],
            "query_blindness": blindness,
            "dev_ndcg@10": round(dev["macro"]["ndcg@10"], 4),
            "dev_delta": round(dev["macro"]["ndcg@10"] - base_dev["macro"]["ndcg@10"], 4),
            "dev_families": {f: round(r["ndcg@10"], 4) for f, r in dev["families"].items()},
            "dev_rerank_p95_ms": described.get("rerank_p95_ms"),
            "train_seconds": round(train_seconds, 1), "throttle": throttle, "device": device,
            "resumed": False,
        }
        # Journal after the checkpoint and before the state: a crash between the two leaves an
        # epoch whose state does not match, which the next run retrains rather than trusts.
        _journal_append(journal, fingerprint, record)
        torch.save({"epoch": epoch, "fingerprint": fingerprint, "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "rng": _rng_snapshot(device)}, state_path)
        records.append(record)
        print(f"   epoch {epoch}: loss {record['train_loss']}  holdout fidelity "
              f"{holdout['weighted']}  query blindness {blindness}  "
              f"dev nDCG@10 {record['dev_ndcg@10']:.4f} "
              f"({record['dev_delta']:+.4f} vs hybrid_rrf_ft)  {train_seconds:.0f}s train",
              flush=True)
        if cooldown and epoch < epochs:
            time.sleep(cooldown)
    return records


TRAINING_COLUMNS = ("epoch", "train_loss", "holdout_fidelity", "holdout_fidelity_unweighted",
                    "query_blindness", "dev_ndcg@10", "dev_delta", "dev_rerank_p95_ms", "train_seconds", "resumed",
                    "promoted")


def _training_markdown(records: list[dict], best: dict, base_dev: dict, gate: dict,
                       disagreement: dict, floor: float | None, shared: dict) -> str:
    out = ["# Distilled reranker", ""]
    out.append(f"- base `{BASE_CROSS_ENCODER}`, RankNet weighted by |Δdiscount@{NDCG_K}|, "
               f"{QUERIES_PER_STEP} queries/step, lr {shared['lr']}, {shared['epochs']} epoch(s), "
               f"device {shared['device']}")
    out.append(f"- judgments `{shared['judgments']}`; corpus `{shared['corpus_hash'][:12]}`; "
               f"fingerprint `{shared['fingerprint']}`")
    out.append(f"- trained on {shared['train_queries']} queries / {shared['train_pairs']} pairs; "
               f"holdout {shared['holdout_queries']} queries")
    out.append(f"- **not distilled: {', '.join(EXCLUDED_FAMILIES)}** — the teacher-agreement gate "
               "failed on it (module docstring). Its `plus_rerank` column is a transfer number.")
    out.append("")
    out.append("Agreement gate, re-checked on the families that train:")
    out.append("")
    for family, ok in gate.items():
        out.append(f"- {'PASS' if ok else 'FAIL'}  {family}: disagreement "
                   f"{disagreement.get(family, 'missing')}")
    out.append("")
    out.append(f"Holdout fidelity floor (a student that reproduces the retriever): {floor}. "
               f"Dev baseline `hybrid_rrf_ft` macro nDCG@10: "
               f"{base_dev['macro']['ndcg@10']:.4f}.")
    out.append("")
    out.append(f"Query blindness (holdout scores vs the same passages under another holdout query; "
               f"~1.0 ignores the query): an epoch above {MAX_QUERY_BLINDNESS} cannot be promoted.")
    out.append("")
    out.append("| epoch | train loss | holdout fidelity (w / unw) | query blindness | dev nDCG@10 "
               "| Δ vs hybrid_rrf_ft | rerank p95 | train s |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in records:
        mark = " **promoted**" if r["epoch"] == best["epoch"] else ""
        p95 = r.get("dev_rerank_p95_ms")
        out.append(f"| {r['epoch']}{mark} | {r['train_loss']} | {r['holdout_fidelity']} / "
                   f"{r['holdout_fidelity_unweighted']} | {r.get('query_blindness')} | "
                   f"{r['dev_ndcg@10']:.4f} | "
                   f"{r['dev_delta']:+.4f} | {'—' if p95 is None else f'{p95}ms'} | "
                   f"{r['train_seconds']} |")
    out.append("")
    out.append(f"Per family on dev, promoted epoch {best['epoch']} vs `hybrid_rrf_ft`:")
    out.append("")
    out.append("| family | hybrid_rrf_ft | plus_rerank | Δ |")
    out.append("|---|---|---|---|")
    for family, ndcg in sorted(best["dev_families"].items()):
        base = base_dev["families"].get(family, {}).get("ndcg@10")
        note = " (not trained on)" if family in EXCLUDED_FAMILIES else ""
        delta = f"{ndcg - base:+.4f}" if base is not None else "—"
        base_cell = f"{base:.4f}" if base is not None else "—"
        out.append(f"| {family}{note} | {base_cell} | {ndcg:.4f} | {delta} |")
    out.append("")
    out.append("Dev, not test: the frozen test cohort is scored once, by `make eval`.")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("WHAT IS IN THIS FILE")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--judgments", default=JUDGMENTS_PATH)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pairs-only", action="store_true",
                    help="build the training pairs and report them; train nothing")
    ap.add_argument("--agreement", default=AGREEMENT_PATH,
                    help="the collector's per-family gate file")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--device", help="mps / cuda / cpu (auto-detected by default)")
    ap.add_argument("--epoch-dir", default=EPOCH_DIR)
    ap.add_argument("--limit", type=int, metavar="Q",
                    help="train on the first Q queries only — a smoke run, which promotes nothing "
                         "and writes no results")
    ap.add_argument("--fresh", action="store_true", help="ignore the journal and start over")
    ap.add_argument("--stop-after", type=int, metavar="N",
                    help="stop after N trained epochs this session; the next run resumes")
    ap.add_argument("--throttle", type=float, default=None, metavar="R",
                    help="sleep R x each step's duration after it")
    ap.add_argument("--cooldown", type=float, default=None, metavar="SECONDS",
                    help="rest between epochs")
    ap.add_argument("--gentle", action="store_true",
                    help="laptop preset: --throttle 0.5 --cooldown 60, unless set explicitly")
    args = ap.parse_args()

    path = Path(args.judgments)
    if not path.exists():
        print(f"no judgments at {path}. Run `make judgments` first — and its gold-agreement gate "
              f"before that.", file=sys.stderr)
        return 1

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    by_id = {q.question_id: q for q in all_qs}

    records, load_stats = load_judgments(path)
    if not records:
        print(f"{path} has {load_stats.get('records', 0)} records and none usable.",
              file=sys.stderr)
        return 1

    pairs, build_stats = build_pairs(records, corpus, by_id)
    stats = summarize(records, pairs, load_stats, build_stats, seed=args.seed,
                      exclude=EXCLUDED_FAMILIES)
    checks = verdicts(stats)
    shared = {
        "judgments": str(path),
        "corpus_hash": corpus.hash(),
        "chunking": json.dumps(corpus.chunking, sort_keys=True),
    }
    report = _markdown(stats, shared, checks)
    print(report)

    results = Path(args.results)
    if args.pairs_only:
        results.mkdir(parents=True, exist_ok=True)
        with (results / "rerank_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(_csv_rows(stats))
        (results / "rerank_pairs.md").write_text(report, encoding="utf-8")
        print(f"\nwritten    {results / 'rerank_pairs.csv'}, {results / 'rerank_pairs.md'}")

    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print(f"\nFAIL: {', '.join(failed)}", file=sys.stderr)
        if not checks["pairs_reorder_the_retriever"]:
            print(f"The teacher agreed with the retriever on "
                  f"{1 - stats['all']['reordering_weight_fraction']:.1%} of the pair weight. A "
                  f"student distilled from this can at best reproduce the bi-encoder, so "
                  f"`plus_rerank` would be a flat row no matter how the training went. Fix the "
                  f"teacher or the prompt before training.", file=sys.stderr)
        return 2
    print("\nall verdicts pass.")
    if args.pairs_only:
        return 0

    # ── the gate, on what trains ──
    from scripts.collect_judgments import MAX_DISAGREEMENT

    if not Path(args.agreement).exists():
        print(f"no agreement file at {args.agreement}. Run `make judgments-check` — training "
              "on judgments whose agreement with gold was never measured is pitfall 16.",
              file=sys.stderr)
        return 1
    disagreement = read_agreement(args.agreement)
    kept, _ = exclude_families(pairs, EXCLUDED_FAMILIES)
    gate = agreement_verdicts(disagreement, sorted({p.family for p in kept}), MAX_DISAGREEMENT)
    for family, ok in gate.items():
        print(f"- {'PASS' if ok else 'FAIL'}  agreement on {family}: "
              f"{disagreement.get(family, 'no row')} (threshold {MAX_DISAGREEMENT})")
    if not all(gate.values()):
        print("\nFAIL: a family that would train fails the agreement gate on its own. Exclude it "
              "with a reason in EXCLUDED_FAMILIES, or fix the teacher.", file=sys.stderr)
        return 2

    train_pairs, holdout_pairs = holdout_split(kept, seed=args.seed)
    if args.limit:
        keep_q = set(sorted({p.question_id for p in train_pairs})[:args.limit])
        train_pairs = [p for p in train_pairs if p.question_id in keep_q]

    # ── truncation, before a single step ──
    from transformers import AutoTokenizer

    from retrieval.rerank import check_lengths, pick_device

    tok = AutoTokenizer.from_pretrained(BASE_CROSS_ENCODER)
    longest = 0
    for g in group_by_query(train_pairs + holdout_pairs):
        longest = max(longest, check_lengths(tok, g.query,
                                             [corpus.passages[pid].text for pid in g.pids]))
    # A cross-query negative meets queries it was never retrieved for, so its pairs are not among
    # those above. The longest training query against every passage that can be drawn bounds them.
    train_groups = group_by_query(train_pairs)
    longest_query = max((g.query for g in train_groups),
                        key=lambda q: len(tok(q)["input_ids"]))
    pool = sorted({g.pids[i] for g in train_groups for i in g.top})
    longest = max(longest, check_lengths(tok, longest_query,
                                         [corpus.passages[pid].text for pid in pool]))
    print(f"\nlongest (query, passage) pair {longest} tokens, limit {MAX_LENGTH}; "
          f"{len(pool)} passages in the cross-query negative pool")

    from eval.run_eval import evaluate

    splits = questions.split_by_entity_cohort(all_qs, seed=args.seed)
    dev_qs = splits[SELECTION_SPLIT]
    base_dev, _ = evaluate(corpus, dev_qs, "hybrid_rrf_ft")
    device = pick_device(args.device)
    throttle = args.throttle if args.throttle is not None else (0.5 if args.gentle else 0.0)
    cooldown = args.cooldown if args.cooldown is not None else (60.0 if args.gentle else 0.0)

    epoch_dir = Path(args.epoch_dir) / "smoke" if args.limit else Path(args.epoch_dir)
    if args.fresh and epoch_dir.exists():
        shutil.rmtree(epoch_dir)
    fingerprint = _fingerprint(corpus_hash=corpus.hash(), chunking_hash=corpus.chunking_hash(),
                               judgments=path, seed=args.seed, epochs=args.epochs, lr=args.lr,
                               per_step=QUERIES_PER_STEP, limit=args.limit)
    floor = retriever_floor(holdout_pairs)
    print(f"device     {device}, throttle {throttle}, cooldown {cooldown}s")
    print(f"training   {len({p.question_id for p in train_pairs})} queries, {len(train_pairs)} "
          f"pairs; holdout floor {floor}; dev hybrid_rrf_ft nDCG@10 "
          f"{base_dev['macro']['ndcg@10']:.4f}\n")

    epochs = train(corpus, dev_qs, train_pairs=train_pairs, holdout_pairs=holdout_pairs,
                   device=device, seed=args.seed, epochs=args.epochs, lr=args.lr,
                   per_step=QUERIES_PER_STEP, epoch_dir=epoch_dir, fingerprint=fingerprint,
                   throttle=throttle, cooldown=cooldown, stop_after=args.stop_after,
                   base_dev=base_dev)
    if len(epochs) < args.epochs:
        print(f"\n{len(epochs)}/{args.epochs} epochs journalled. Nothing promoted and no results "
              "written until the last one lands — a table of the epochs that finished first is "
              "not the experiment.")
        return 0
    if args.limit:
        print("\n--limit is a smoke run: nothing promoted, no results written.")
        return 0

    # Selection on dev, once (pitfall 13), among the epochs that read the query. Ties go to the
    # earlier epoch — less training, same score.
    eligible = [r for r in epochs if r.get("query_blindness") is not None
                and r["query_blindness"] <= MAX_QUERY_BLINDNESS]
    if not eligible:
        print(f"\nFAIL: every epoch's query blindness is above {MAX_QUERY_BLINDNESS} "
              f"({', '.join(str(r.get('query_blindness')) for r in epochs)}). The student scores "
              "passages without reading the query; nothing promoted, no results written.",
              file=sys.stderr)
        return 2
    best = max(eligible, key=lambda r: (r["dev_ndcg@10"], -r["epoch"]))
    promoted = Path(FT_RERANK_MODEL)
    staging = promoted.with_name(promoted.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(best["checkpoint"], staging)
    _replace_dir(staging, promoted)

    for r in epochs:
        r["promoted"] = r["epoch"] == best["epoch"]
    summary = {**shared, "fingerprint": fingerprint, "lr": args.lr, "epochs": args.epochs,
               "device": device, "train_queries": len({p.question_id for p in train_pairs}),
               "train_pairs": len(train_pairs),
               "holdout_queries": len({p.question_id for p in holdout_pairs})}
    results.mkdir(parents=True, exist_ok=True)
    with (results / "rerank_training.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRAINING_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(epochs)
    md = _training_markdown(epochs, best, base_dev, gate, disagreement, floor, summary)
    (results / "rerank_training.md").write_text(md + "\n", encoding="utf-8")
    (results / "rerank_training.json").write_text(json.dumps(
        {**summary, "excluded_families": list(EXCLUDED_FAMILIES), "holdout_floor": floor,
         "base_dev_ndcg@10": base_dev["macro"]["ndcg@10"], "epochs_run": epochs},
        indent=2) + "\n", encoding="utf-8")
    print("\n" + md)
    print(f"\npromoted   epoch {best['epoch']} -> {promoted}")
    print(f"written    {results / 'rerank_training.csv'}, {results / 'rerank_training.md'}")
    print("next       make rerank-sweep   (dev: depth x nDCG@10 x p95, plus the MS MARCO control)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
