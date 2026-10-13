"""The ONLY place metrics are computed for a reported number.

One nDCG implementation, used by training checkpoints, the ablation table and the leaderboard
alike. The maths lives in `xrecall_bench/metrics.py` so it can ship in the package; this file is
the single caller that turns it into a row in `results/`.

If a training script grows its own quick nDCG "just to watch the curve", the curve and the table
will disagree at some point and there is no way to tell which was right. Import from here.

Usage
-----
    python -m eval.run_eval --configs bm25,dense_base,hybrid_rrf --split dev
    python -m eval.run_eval --split test --ablation

Rules this file enforces
------------------------
- Retrieval and end-to-end metrics reported SIDE BY SIDE, never one alone.
- Per family, always. The average is for the abstract.
- Gold sets expanded from the fact table at call time via Corpus.relevant_passages.
- Gold-set size per family reported alongside recall@k — a family whose gold set exceeds k is
  unwinnable at that k, and that must be visible rather than read as a model failure.
- Family 7's judged prose column is separate and flagged. No LLM judge touches the headline.
- Abstention P/R always accompanied by the false-abstain rate on families 1-7.

The cumulative ablation (--ablation), which IS the project — every row a day of work and a claim
that can be defended:

    BM25 -> dense (off-the-shelf) -> hybrid RRF -> + fine-tuned embeddings
         -> + distilled reranker -> + graph traversal -> + decomposition

The rows where a component does NOTHING are as valuable as the rows where it helps. Graph
traversal should move multi-hop and temporal and leave the other five flat; if it moves
everything, there is a leak.

Writes results/ablation.csv.

STATUS — read before quoting a number out of this file
------------------------------------------------------
The answerer exists (`retrieval/answer.py`, extractive), so a run scores both layers by default:
retrieval from `leaderboard.score`, end-to-end from `metrics.end_to_end` over the SAME ranked list
(one search per question, shared — `_Memo`), and abstention P/R with its false-abstain rate on a
`family=unanswerable` row. `--retrieval-only` skips the answerer and stamps `layers=retrieval`.

The abstention threshold is tuned ONCE, on dev (`--tune-abstention`, pitfall 13), and written to
results/abstention.json; every later run reads it from there. A test run refuses to answer without
it, rather than reporting an abstention column from a threshold nobody measured.

`--ablation` scores every row whose component exists and names the ones that do not
(`index.UNBUILT_CONFIGS` — decomposition, which is on the roadmap's cut list), in the output and on
stderr, so a six-row table can never be read as the seven-row one. Writes results/ablation.csv.

`--rerank-sweep` is Part 6's latency table: every rerank config once per depth in
`rerank.RERANK_DEPTHS`, with p95. Its depth-0 row must equal the row below it in the ladder
exactly; the gate checks that whenever both were scored in the same run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval import answer as answerer
from retrieval.index import CONFIGS, DIAGNOSTIC_CONFIGS, UNBUILT_CONFIGS, Index, config_for
from retrieval.rerank import RERANK_DEPTHS
from xrecall_bench import graph, leaderboard, metrics, questions
from xrecall_bench.corpus import Corpus

BASELINE_CONFIGS = ("bm25", "dense_base", "hybrid_rrf")

# The Part 5 gate: if hybrid RRF already retrieves nearly everything, the corpus is too easy and no
# amount of fine-tuning will produce a defensible delta on it. Checked here, before any training
# spend, and reported as a verdict rather than left to the reader's judgement.
NEAR_CEILING_RECALL_20 = 0.95

# The graph gate. Part 7's claim is narrow and falsifiable: traversal is structured filtering over
# entities, so it can only help the families whose answers span entities or need one entity's
# passages separated from its siblings'. If it moves the other families too, the restriction is
# correlated with the gold labels through something other than the graph — and the honest name for
# that is a leak, not a result.
GRAPH_MOVES = ("multi_hop_dependency", "temporal_change")

# nDCG@10 movement below this counts as flat. Retrieval here is deterministic, so this is not a
# noise band: it is how much reshuffling RRF does to families the graph should be irrelevant to,
# simply by adding a second ranking. Above it, something is actually happening.
GRAPH_FLAT_TOLERANCE = 0.01

# A component that helps two families is a component. One that helps most of them is a leak. The
# threshold is a majority of the families it was supposed to leave alone.
GRAPH_LEAK_FRACTION = 0.5

# Each diagnostic config and the row it is the diagnostic FOR. Pairing them here rather than by
# string-munging the name is what stops a future `plus_x_graph` from being silently compared
# against the wrong baseline.
GRAPH_PAIRS = (
    ("hybrid_rrf", "hybrid_rrf_graph"),
    ("hybrid_rrf_ft", "hybrid_rrf_ft_graph"),
)

# `--graph-sweep`. The hops=0 row is the one that matters and it is not a degenerate case: it
# resolves the question's entities and restricts to their passages WITHOUT WALKING ANYTHING. So
# hops=0 is a pure structured entity filter and hops>0 is that filter plus traversal, which makes
# the difference between those rows the only honest measurement of what traversal itself bought.
# Without it, a graph row that is really just an entity filter reports as a graph result — and
# "GraphRAG helped" is the most over-claimed sentence in this whole area.
#
# Direction is swept because nothing at query time reveals it (see graph.BOTH_DIRECTIONS). The
# single-direction rows are not deployable configs; they are the oracle, and the gap between the
# better of them and `both` is the headroom a direction classifier could recover.
GRAPH_CONFIGS = frozenset(plus for _, plus in GRAPH_PAIRS)
# Configs whose graph settings a sweep may vary: the diagnostics, and the cumulative graph row.
GRAPH_SWEEPABLE = GRAPH_CONFIGS | {"plus_graph"}

# Each rerank config and the row it must reproduce at depth 0. Depth 0 keeps the checkpoint named
# and runs nothing, so any difference from this row is the rerank stage touching something other
# than the order of its head — the tail, the fusion, or the candidate depth.
RERANK_BASE = {
    "plus_rerank": "hybrid_rrf_ft",
    "plus_rerank_msmarco": "hybrid_rrf_ft",
    "plus_graph": "hybrid_rrf_ft_graph",
}

# The families the distilled reranker never trained on (scripts/train_reranker.EXCLUDED_FAMILIES,
# restated here only to label the gate's output — the trainer's tuple is the one that decides).
# Their rerank row is a transfer number, not a distillation number, and is printed as such.
UNTRAINED_RERANK_FAMILIES = ("synthesis",)

GRAPH_SWEEP = (
    (0, "both"),          # direction is inert at zero hops — the entity-filter control
    (1, "both"), (1, "dependents"), (1, "dependencies"),
    (2, "both"), (2, "dependents"), (2, "dependencies"),
)

# The tuned threshold, written by `--tune-abstention` on dev and read by every later run.
ABSTENTION_FILE = "abstention.json"

# Per-family end-to-end columns, next to the retrieval ones on the same row (the side-by-side rule).
E2E_COLUMNS = ("e2e_n", "e2e_score", "e2e_abstained", "citation_precision", "citation_recall",
               "answer_value_match")
# Only on the `unanswerable` row: family 8 is scored as a set, never per question.
ABSTENTION_COLUMNS = ("abstain_threshold", "abstain_precision", "abstain_recall", "abstain_f1",
                      "false_abstain_rate", "recall_plausible_but_absent",
                      "recall_nonexistent_entity", "route_accuracy")

CSV_COLUMNS = (
    "config", "split", "family", "n",
    "recall@1", "recall@5", "recall@20", "precision@20", "ndcg@10", "mrr",
    *E2E_COLUMNS, *ABSTENTION_COLUMNS,
    "gold_size_mean", "gold_size_median", "gold_size_max", "gold_exceeds_k_pct",
    "layers", "corpus_hash", "chunking_hash", "embed_model", "components",
    # The truncation audit travels with the numbers. A results file that cannot answer "was
    # anything silently truncated when this was scored" is the file that made the mistake possible.
    "max_seq_length", "max_passage_tokens",
    # Blank for every non-graph row, and that is right: these are the settings that distinguish
    # two graph rows from each other, so a sweep whose CSV omitted them would be a file of
    # duplicate config names with different numbers.
    "graph_hops", "graph_direction", "graph_fired_rate", "graph_pool_fraction_mean",
    # Blank for every row without a reranker. Depth is what distinguishes the rows of a sweep, and
    # the latency columns are the reason the sweep exists.
    "rerank_model", "rerank_depth", "rerank_fusion_weight", "search_p95_ms", "rerank_p95_ms",
)


def evaluate(corpus, qs, config_name: str, *, k: int = 20, embed_model: str | None = None,
             cache_dir: str | None = None, graph_hops: int | None = None,
             graph_direction: str | None = None, rerank_model: str | None = None,
             rerank_depth: int | None = None, answer: bool = False,
             abstain_threshold: float | None = None) -> tuple[dict, dict]:
    """Score one named config. Returns (leaderboard results, retriever description).

    `embed_model` overrides the checkpoint the config would resolve on its own. It exists for one
    caller — the Part 5 training script, scoring each epoch's checkpoint as it is written — and it
    is the reason that script has no nDCG of its own. A training curve computed by the trainer and
    a table computed here would eventually disagree, with no way to tell which was right.

    `cache_dir` moves the vector cache. Per-epoch checkpoints are scored once and never again, and
    their embeddings would otherwise pile up next to the ones the reported rows are scored from.

    `graph_hops` / `graph_direction` override the graph layer's settings for the sweep. They refuse
    on a config with no graph rather than being ignored, so a sweep cannot silently produce seven
    identical rows under seven different labels.

    `rerank_model` and `rerank_depth` are the same two ideas for Part 6: the trainer scores each
    epoch's checkpoint through here, and the sweep sets the depth. Both refuse on a config with no
    rerank stage, for the same reason.
    """
    config = config_for(config_name, corpus.chunking, embed_model=embed_model,
                        rerank_model=rerank_model)
    if rerank_depth is not None:
        if config.rerank_model is None:
            raise ValueError(f"config {config_name!r} has no rerank stage to configure")
        config.rerank_depth = rerank_depth
    if cache_dir is not None:
        config.cache_dir = cache_dir
    if graph_hops is not None or graph_direction is not None:
        if not config.use_graph:
            raise ValueError(f"config {config_name!r} has no graph layer to configure")
        config.graph_hops = config.graph_hops if graph_hops is None else graph_hops
        config.graph_direction = (config.graph_direction if graph_direction is None
                                  else graph_direction)
    index = Index(corpus, config)
    if not answer:
        return leaderboard.score(index, corpus, qs, k=k), index.describe()
    retriever = _Memo(index)
    results = leaderboard.score(retriever, corpus, qs, k=k)
    results["end_to_end"] = end_to_end(retriever, corpus, qs, depth=results["scored_depth"],
                                       threshold=abstain_threshold)
    return results, index.describe()


class _Memo:
    """One search per question, shared by the retrieval and end-to-end layers.

    Scoring the answerer through a second `search` call would run the reranker twice and double
    the p95 the row reports; it would also let the two layers see different lists if anything in
    the stack were ever non-deterministic.
    """

    def __init__(self, index):
        self.index = index
        self._seen: dict[tuple[str, int], list[str]] = {}

    def search(self, query: str, k: int) -> list[str]:
        if (query, k) not in self._seen:
            self._seen[(query, k)] = self.index.search(query, k)
        return self._seen[(query, k)]


def end_to_end(retriever, corpus, qs, *, depth: int, threshold: float | None) -> dict:
    """Answer every question from its retrieved list; aggregate per family, plus abstention.

    Every question is answered, family 8 included — abstention is only measurable over both the
    questions that should be refused and the ones that should not.
    """
    predictions, rows, evidence = {}, [], {}
    for q in qs:
        passages = retriever.search(q.text, depth)
        pred = answerer.answer(q.text, passages, corpus, threshold=threshold)
        predictions[q.question_id] = pred
        evidence[q.question_id] = pred["evidence"]
        rows.append(metrics.end_to_end(q, pred, corpus))

    families = {}
    for family in sorted({r["family"] for r in rows if r["scored_by"] == "end_to_end"}):
        mine = [r for r in rows if r["family"] == family]

        def avg(key, mine=mine):
            values = [float(r[key]) for r in mine if r[key] is not None]
            return sum(values) / len(values) if values else None

        families[family] = {"e2e_n": len(mine), "e2e_score": avg("score"),
                            "e2e_abstained": sum(r["abstained"] for r in mine) / len(mine),
                            "citation_precision": avg("citation_precision"),
                            "citation_recall": avg("citation_recall"),
                            "answer_value_match": avg("answer_value_match")}
    scored = [f["e2e_score"] for f in families.values() if f["e2e_score"] is not None]
    return {"families": families,
            "macro": {"e2e_score": sum(scored) / len(scored) if scored else None},
            "abstention": metrics.abstention_prf(predictions, qs),
            "threshold": threshold,
            "route_accuracy": answerer.route_accuracy(qs)["overall"],
            "evidence": evidence}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("STATUS")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--configs", default=",".join(BASELINE_CONFIGS),
                    help=f"comma-separated. Ablation rows: {', '.join(CONFIGS)}. "
                         f"Diagnostics (not ablation rows): {', '.join(DIAGNOSTIC_CONFIGS)}")
    ap.add_argument("--split", default="dev", choices=("train", "dev", "test"))
    ap.add_argument("--ablation", action="store_true",
                    help="the cumulative ablation: every built row of CONFIGS, in order")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--embed-model",
                    help="override the checkpoint the dense configs resolve on their own — for "
                         "scoring one epoch of the Part 5 fine-tune")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", help="csv filename inside --results (default baselines.csv)")
    ap.add_argument("--graph-sweep", action="store_true",
                    help="score every graph config in --configs once per (hops, direction) in "
                         "GRAPH_SWEEP, including the hops=0 entity-filter control")
    ap.add_argument("--graph-hops", type=int, help="override the graph layer's hop budget")
    ap.add_argument("--graph-direction", choices=graph.TRAVERSAL_DIRECTIONS,
                    help="override the graph layer's traversal direction")
    ap.add_argument("--rerank-sweep", action="store_true",
                    help="score every rerank config in --configs once per depth in "
                         f"{RERANK_DEPTHS}, with p95 latency")
    ap.add_argument("--rerank-depth", type=int, help="override the rerank stage's depth")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="skip the answerer; rows are stamped layers=retrieval")
    ap.add_argument("--tune-abstention", action="store_true",
                    help="dev only: sweep the abstention threshold on the LAST config in this run "
                         f"and write it to results/{ABSTENTION_FILE}")
    args = ap.parse_args()

    threshold = None
    threshold_path = Path(args.results) / ABSTENTION_FILE
    if args.tune_abstention:
        if args.split != "dev" or args.retrieval_only:
            print("--tune-abstention runs on dev, with the answerer (pitfall 13).", file=sys.stderr)
            return 2
    elif not args.retrieval_only:
        if threshold_path.exists():
            threshold = json.loads(threshold_path.read_text())["threshold"]
        elif args.split == "test":
            print(f"No {threshold_path}: tune the abstention threshold on dev first "
                  "(make tune-abstention). Test is scored once, with a frozen threshold.",
                  file=sys.stderr)
            return 2
        else:
            print(f"NOTE: no {threshold_path}; abstaining only where extraction is empty.",
                  file=sys.stderr)

    if args.split == "test":
        print(
            "NOTE: scoring on TEST. The test cohort is for the final ablation, once. Baselines and\n"
            "every threshold are tuned on dev (pitfall 13).",
            file=sys.stderr,
        )

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    splits = questions.split_by_entity_cohort(all_qs, seed=args.seed)
    qs = splits[args.split]
    ratios = questions.observed_ratios(splits)

    print(f"corpus     {args.corpus}  hash {corpus.hash()[:12]}  chunking {corpus.chunking}")
    print(f"split      {args.split}: {len(qs)} questions "
          f"({ratios[args.split]:.0%} of {len(all_qs)}; target "
          f"{questions.SPLIT_RATIOS[args.split]:.0%})")

    if args.ablation:
        config_names = [c for c in CONFIGS if c not in UNBUILT_CONFIGS]
        print(f"ablation   {len(config_names)} of {len(CONFIGS)} rows; NOT BUILT, so absent from "
              f"the table: {', '.join(UNBUILT_CONFIGS)}", file=sys.stderr)
    else:
        config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    rows: list[dict] = []
    runs: list[dict] = []
    for plan in _plan_runs(config_names, args):
        results, described = evaluate(corpus, qs, plan["config"], k=args.k,
                                      embed_model=args.embed_model,
                                      graph_hops=plan["graph_hops"],
                                      graph_direction=plan["graph_direction"],
                                      rerank_depth=plan["rerank_depth"],
                                      answer=not args.retrieval_only,
                                      abstain_threshold=threshold)
        runs.append({**plan, "results": results, "described": described})
        print()
        print(f"── {plan['label']} ── {json.dumps(described, sort_keys=True)}")
        print(leaderboard.to_markdown(results))
        if "end_to_end" in results:
            _print_end_to_end(results["end_to_end"])
        rows += _csv_rows(plan["config"], args.split, results, described, corpus)

    if args.tune_abstention:
        last = runs[-1]
        tuned = answerer.tune_abstention(qs, last["results"]["end_to_end"]["evidence"])
        if tuned["best"] is None:
            print("abstention tuning found no threshold that abstains at all", file=sys.stderr)
            return 1
        threshold_path.parent.mkdir(parents=True, exist_ok=True)
        threshold_path.write_text(json.dumps({
            "threshold": tuned["best"]["threshold"], "tuned_on": "dev", "config": last["label"],
            "corpus_hash": corpus.hash(), "objective": tuned["objective"], "best": tuned["best"],
            "sweep": tuned["sweep"]}, indent=1) + "\n")
        print(f"abstention threshold {tuned['best']['threshold']} (dev, {last['label']}): "
              f"F1 {tuned['best']['f1']:.3f}, false-abstain "
              f"{tuned['best']['false_abstain_rate']:.3f} -> {threshold_path}")
        print("Re-run without --tune-abstention to score every row at the frozen threshold.")

    default_out = "ablation.csv" if args.ablation else "baselines.csv"
    out_path = Path(args.results) / (args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written    {out_path}")

    # Both verdicts print, whatever either one decides. A gate that suppresses the next gate's
    # output makes the second failure invisible until the first is fixed.
    scored = {run["config"]: run["results"] for run in runs}
    return max(_report_ceiling_verdict(scored, args.k), _report_graph_verdict(runs),
               _report_rerank_verdict(runs))


def _plan_runs(config_names: list[str], args) -> list[dict]:
    """One dict per scoring pass. A config is swept only along the axis it has: re-scoring BM25
    seven times under seven graph settings, or four times under four rerank depths, would put
    identical baseline rows in the CSV and invite someone to average them.

    `plus_graph` has both axes and is swept along whichever was asked for — never the product,
    which would be 28 rows nobody asked to read.
    """
    graph_sweep = getattr(args, "graph_sweep", False)
    rerank_sweep = getattr(args, "rerank_sweep", False)
    planned = []
    for name in config_names:
        base = {"config": name, "graph_hops": None, "graph_direction": None,
                "rerank_depth": getattr(args, "rerank_depth", None) if name in RERANK_BASE
                else None}
        if name in GRAPH_SWEEPABLE and graph_sweep:
            planned += [{**base, "graph_hops": h, "graph_direction": d}
                        for h, d in GRAPH_SWEEP]
        elif name in RERANK_BASE and rerank_sweep:
            planned += [{**base, "rerank_depth": depth} for depth in RERANK_DEPTHS]
        elif name in GRAPH_SWEEPABLE:
            planned.append({**base, "graph_hops": args.graph_hops,
                            "graph_direction": args.graph_direction})
        else:
            planned.append(base)
    for plan in planned:
        label = plan["config"]
        if plan["graph_hops"] is not None or plan["graph_direction"] is not None:
            label += f" hops={plan['graph_hops']} {plan['graph_direction']}"
        if plan["rerank_depth"] is not None:
            label += f" depth={plan['rerank_depth']}"
        plan["label"] = label
    return planned


def _csv_rows(config: str, split: str, results: dict, described: dict, corpus) -> list[dict]:
    shared = {
        "config": config,
        "split": split,
        # Every row records what produced it. A results file that cannot be traced to a corpus
        # hash and a chunking hash is a number without provenance (pitfall 18).
        "layers": "retrieval+end_to_end" if "end_to_end" in results else "retrieval",
        "corpus_hash": corpus.hash(),
        "chunking_hash": corpus.chunking_hash(),
        "embed_model": described["embed_model"] or "",
        "components": "+".join(described["components"]),
        "max_seq_length": described.get("max_seq_length", ""),
        "max_passage_tokens": described.get("max_passage_tokens", ""),
        **{column: ("" if described.get(column) is None else described[column]) for column in
           ("graph_hops", "graph_direction", "graph_fired_rate", "graph_pool_fraction_mean",
            "rerank_model", "rerank_depth", "rerank_fusion_weight", "search_p95_ms",
            "rerank_p95_ms")},
    }
    e2e = results.get("end_to_end")
    rows = []
    for family, row in results["families"].items():
        rows.append({**shared, "family": family, **{c: row.get(c) for c in CSV_COLUMNS
                                                    if c in row},
                     **(e2e["families"].get(family, {}) if e2e else {})})
    rows.append({**shared, "family": "macro", "n": results["questions_scored"],
                 **{c: results["macro"].get(c) for c in CSV_COLUMNS if c in results["macro"]},
                 **(e2e["macro"] if e2e else {})})
    if e2e:
        a = e2e["abstention"]
        rows.append({**shared, "family": "unanswerable", "n": a["unanswerable_n"],
                     "abstain_threshold": e2e["threshold"], "abstain_precision": a["precision"],
                     "abstain_recall": a["recall"], "abstain_f1": a["f1"],
                     "false_abstain_rate": a["false_abstain_rate"],
                     **{f"recall_{mode}": m["recall"] for mode, m in a["by_mode"].items()},
                     "route_accuracy": e2e["route_accuracy"]})
    return rows


def _print_end_to_end(e2e: dict) -> None:
    print()
    print(f"  {'family':<26} {'e2e':>7} {'abstained':>9} {'cite P':>7} {'cite R':>7}")
    for family, row in e2e["families"].items():
        print(f"  {family:<26} {_num(row['e2e_score']):>7} {row['e2e_abstained']:>9.3f} "
              f"{_num(row['citation_precision']):>7} {_num(row['citation_recall']):>7}")
    a = e2e["abstention"]
    print(f"  macro e2e {_num(e2e['macro']['e2e_score'])}; abstention @ {e2e['threshold']}: "
          f"P {_num(a['precision'])} R {_num(a['recall'])} F1 {_num(a['f1'])}, false-abstain "
          f"{a['false_abstain_rate']:.3f} (" + ", ".join(
              f"{mode} R {m['recall']:.3f}" for mode, m in a["by_mode"].items())
          + f"); route accuracy {e2e['route_accuracy']:.3f}")


def _num(value) -> str:
    return "—" if value is None else f"{value:.3f}"


def _report_ceiling_verdict(scored: dict[str, dict], k: int) -> int:
    """Part 5's gate, stated as a verdict: is this corpus still worth training on?"""
    hybrid = scored.get("hybrid_rrf")
    if not hybrid:
        return 0
    print()
    print("── the Part 5 gate ──")
    macro = hybrid["macro"]["recall@20"]
    per_family = {f: row["recall@20"] for f, row in hybrid["families"].items()}
    saturated = sorted(f for f, v in per_family.items() if v >= NEAR_CEILING_RECALL_20)
    print(f"hybrid_rrf macro recall@20 = {macro:.3f} (near-ceiling threshold "
          f"{NEAR_CEILING_RECALL_20})")
    if saturated:
        print(f"saturated families: {', '.join(saturated)}")
    if macro >= NEAR_CEILING_RECALL_20:
        print(
            "FAIL — hybrid is already near-ceiling. The corpus is too easy: go back to Part 2 and\n"
            "make the near-duplicates harder before training anything. Finding this out now costs\n"
            "a day; finding it out after the fine-tune costs two weeks."
        )
        return 1
    print("PASS — there is headroom for the trained rows to move into.")
    return 0


def _report_graph_verdict(runs: list[dict]) -> int:
    """Part 7's gate: did graph traversal move the two families it claims, and only those?

    Reported per family as a delta, because that is the only form in which the claim is
    falsifiable. A macro average cannot tell "moved multi-hop by 8 points" from "moved everything
    by 1", and the second one is a leak wearing the first one's average.

    A NULL verdict — nothing moved anywhere — exits 0 on purpose. The spec says rows where a
    component does nothing are as valuable as rows where it helps, and this project has to be able
    to REPORT that outcome; failing the run would mean the only way to publish a null result is to
    delete the check that found it. A leak exits non-zero, because that number must not be
    published at all.
    """
    # Keyed graph-config -> its baseline, and NOT `dict(GRAPH_PAIRS)`. That reads base -> graph,
    # which is the same tuple in the other direction and produced a gate that compared the
    # baseline against the graph run and printed every delta with the wrong sign — the RRF-era
    # cousin of pitfall 12, and just as plausible-looking. `test_the_gate_reports_the_graph_run_
    # minus_the_baseline` is the assertion that stops it coming back.
    base_of = {plus: base for base, plus in GRAPH_PAIRS}
    baselines = {run["config"]: run for run in runs if run["config"] in base_of.values()}
    graph_runs = [run for run in runs if run["config"] in base_of
                  and base_of[run["config"]] in baselines]
    if not graph_runs:
        return 0

    status = 0
    for run in graph_runs:
        base = baselines[base_of[run["config"]]]
        print()
        print(f"── the graph gate: {run['label']} vs {base['label']} ──")
        families = sorted(set(base["results"]["families"]) & set(run["results"]["families"]))
        deltas = {
            family: run["results"]["families"][family]["ndcg@10"]
                    - base["results"]["families"][family]["ndcg@10"]
            for family in families
        }
        for family in families:
            expected = "expected" if family in GRAPH_MOVES else "flat"
            moved = "moved" if abs(deltas[family]) >= GRAPH_FLAT_TOLERANCE else "—"
            print(f"  {family:<26} {deltas[family]:+.4f}  ({expected}, {moved})")

        target = [f for f in families if f in GRAPH_MOVES]
        other = [f for f in families if f not in GRAPH_MOVES]
        helped_target = [f for f in target if deltas[f] >= GRAPH_FLAT_TOLERANCE]
        helped_other = [f for f in other if deltas[f] >= GRAPH_FLAT_TOLERANCE]
        hurt = [f for f in families if deltas[f] <= -GRAPH_FLAT_TOLERANCE]

        if other and len(helped_other) >= GRAPH_LEAK_FRACTION * len(other):
            print(
                f"FAIL (leak) — the graph improved {len(helped_other)} of the {len(other)} "
                f"families it should not touch: {', '.join(helped_other)}.\n"
                "Structured filtering on entities cannot help a family whose answer lives in one "
                "passage, so the restriction is correlated with the gold labels some other way.\n"
                "Check first that the pool is not being seeded from Question.entity_ids, which "
                "for family 3 contains the answer."
            )
            status = 1
        elif not helped_target:
            print(
                f"NULL — neither {' nor '.join(GRAPH_MOVES)} moved by "
                f"{GRAPH_FLAT_TOLERANCE}. This is a publishable row, not a bug: read "
                "graph_fired_rate and graph_pool_fraction_mean above before concluding anything "
                "about traversal, because a restriction that rarely fires and a restriction that "
                "fires and does not discriminate are different findings."
            )
        else:
            print(f"PASS — moved {', '.join(helped_target)} and left the rest flat.")
        if hurt:
            print(f"note: regressed {', '.join(hurt)} — report it, do not tune it away on test.")
    return status


def _report_rerank_verdict(runs: list[dict]) -> int:
    """Part 6's gate: the identity row, then the sweep, then the control.

    The identity check is the only part that can fail. A depth-0 row that differs from its base by
    anything means the rerank stage is touching more than the order of its head, and every rerank
    number from this run is then measuring that bug as well — so it exits non-zero. Whether the
    reranker HELPED is reported and never gated: a distilled reranker that does nothing is a row
    the table is allowed to contain.
    """
    rerank_runs = [run for run in runs if run["config"] in RERANK_BASE]
    if not rerank_runs:
        return 0
    by_config = {run["config"]: run for run in runs if run["config"] not in RERANK_BASE}

    status = 0
    print()
    print("── the rerank gate ──")
    for run in rerank_runs:
        base = by_config.get(RERANK_BASE[run["config"]])
        if run["rerank_depth"] == 0 or run["described"].get("rerank_depth") == 0:
            if base is None:
                print(f"  {run['label']}: identity row, but {RERANK_BASE[run['config']]} was not "
                      "scored in this run — nothing to compare it to.")
            elif run["results"]["families"] == base["results"]["families"]:
                print(f"  {run['label']}: identical to {base['label']}  PASS")
            else:
                print(f"  {run['label']}: DIFFERS from {base['label']}  FAIL — the rerank stage "
                      "changed something other than the order of its head.")
                status = 1

    print()
    print(f"  {'row':<34} {'nDCG@10':>8} {'Δ base':>8} {'search p95':>11} {'rerank p95':>11}")
    for run in rerank_runs:
        base = by_config.get(RERANK_BASE[run["config"]])
        ndcg = run["results"]["macro"]["ndcg@10"]
        delta = f"{ndcg - base['results']['macro']['ndcg@10']:+.4f}" if base else "—"
        d = run["described"]
        print(f"  {run['label']:<34} {ndcg:>8.4f} {delta:>8} "
              f"{_ms(d.get('search_p95_ms')):>11} {_ms(d.get('rerank_p95_ms')):>11}")

    deepest = {}
    for run in rerank_runs:
        if (run["described"].get("rerank_depth") or 0) > 0:
            seen = deepest.get(run["config"])
            if seen is None or run["described"]["rerank_depth"] > seen["described"]["rerank_depth"]:
                deepest[run["config"]] = run
    for config, run in deepest.items():
        base = by_config.get(RERANK_BASE[config])
        if base is None:
            continue
        print()
        print(f"  per family, {run['label']} vs {base['label']}:")
        for family in sorted(run["results"]["families"]):
            if family not in base["results"]["families"]:
                continue
            delta = (run["results"]["families"][family]["ndcg@10"]
                     - base["results"]["families"][family]["ndcg@10"])
            note = ("  (never trained on — a transfer number)"
                    if family in UNTRAINED_RERANK_FAMILIES and config != "plus_rerank_msmarco"
                    else "")
            print(f"    {family:<26} {delta:+.4f}{note}")

    treated, control = deepest.get("plus_rerank"), deepest.get("plus_rerank_msmarco")
    if treated and control and (treated["described"]["rerank_depth"]
                                == control["described"]["rerank_depth"]):
        gap = (treated["results"]["macro"]["ndcg@10"]
               - control["results"]["macro"]["ndcg@10"])
        print()
        print(f"  distilled vs off-the-shelf MS MARCO at depth "
              f"{treated['described']['rerank_depth']}: {gap:+.4f} macro nDCG@10 — "
              + ("the judgments bought something." if gap > 0 else
                 "the judgments did not beat a free checkpoint. Report it."))
    return status


def _ms(value) -> str:
    return "—" if value is None else f"{value:.1f}ms"


if __name__ == "__main__":
    raise SystemExit(main())
