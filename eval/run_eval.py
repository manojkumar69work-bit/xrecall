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
Only the retrieval layer exists. There is no answerer yet (`retrieval/answer.py` is a stub), so
end-to-end, grounding and abstention have nothing to score, and the side-by-side rule above cannot
be honoured. Rather than print a retrieval-only table that looks like the finished one, this file
requires `--retrieval-only` to be passed explicitly and stamps `layers=retrieval` into every row
it writes. When the answerer lands, that flag stops being required and the missing columns fill in.

`--ablation` needs configs that do not exist yet (reranker, decomposition) and says so rather
than emitting a short table under the name of the full one. Graph traversal now exists, but only
as the `hybrid_rrf_graph` diagnostic: the cumulative `plus_graph` row sits on top of the reranker,
and scoring the graph against a baseline the finished table will not contain would put a number in
results/ that no row of the final ablation corresponds to.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.index import CONFIGS, DIAGNOSTIC_CONFIGS, Index, config_for
from xrecall_bench import graph, leaderboard, questions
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
GRAPH_SWEEP = (
    (0, "both"),          # direction is inert at zero hops — the entity-filter control
    (1, "both"), (1, "dependents"), (1, "dependencies"),
    (2, "both"), (2, "dependents"), (2, "dependencies"),
)

CSV_COLUMNS = (
    "config", "split", "family", "n",
    "recall@1", "recall@5", "recall@20", "precision@20", "ndcg@10", "mrr",
    "gold_size_mean", "gold_size_median", "gold_size_max", "gold_exceeds_k_pct",
    "layers", "corpus_hash", "chunking_hash", "embed_model", "components",
    # The truncation audit travels with the numbers. A results file that cannot answer "was
    # anything silently truncated when this was scored" is the file that made the mistake possible.
    "max_seq_length", "max_passage_tokens",
    # Blank for every non-graph row, and that is right: these are the settings that distinguish
    # two graph rows from each other, so a sweep whose CSV omitted them would be a file of
    # duplicate config names with different numbers.
    "graph_hops", "graph_direction", "graph_fired_rate", "graph_pool_fraction_mean",
)


def evaluate(corpus, qs, config_name: str, *, k: int = 20, embed_model: str | None = None,
             cache_dir: str | None = None, graph_hops: int | None = None,
             graph_direction: str | None = None) -> tuple[dict, dict]:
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
    """
    config = config_for(config_name, corpus.chunking, embed_model=embed_model)
    if cache_dir is not None:
        config.cache_dir = cache_dir
    if graph_hops is not None or graph_direction is not None:
        if not config.use_graph:
            raise ValueError(f"config {config_name!r} has no graph layer to configure")
        config.graph_hops = config.graph_hops if graph_hops is None else graph_hops
        config.graph_direction = (config.graph_direction if graph_direction is None
                                  else graph_direction)
    index = Index(corpus, config)
    return leaderboard.score(index, corpus, qs, k=k), index.describe()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("STATUS")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--configs", default=",".join(BASELINE_CONFIGS),
                    help=f"comma-separated. Ablation rows: {', '.join(CONFIGS)}. "
                         f"Diagnostics (not ablation rows): {', '.join(DIAGNOSTIC_CONFIGS)}")
    ap.add_argument("--split", default="dev", choices=("train", "dev", "test"))
    ap.add_argument("--ablation", action="store_true",
                    help="the cumulative ablation (needs components that do not exist yet)")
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
    ap.add_argument("--retrieval-only", action="store_true",
                    help="required while there is no answerer — see the STATUS section")
    args = ap.parse_args()

    if args.ablation:
        print(
            "--ablation is the cumulative table and it needs every component. The Part 5\n"
            "fine-tune exists (dense_ft, hybrid_rrf_ft) and so does graph traversal; the Part 6\n"
            "reranker and decomposition do not, and `plus_graph` is a row ON TOP of the reranker\n"
            "so it cannot be scored before it. Emitting five rows under the name `ablation.csv`\n"
            "would put a table in results/ that claims to be the project's headline result while\n"
            "missing two of its seven rows. For now run\n"
            "--configs bm25,dense_base,hybrid_rrf,dense_ft,hybrid_rrf_ft, and\n"
            "--configs hybrid_rrf,hybrid_rrf_graph (`make graph`) for the graph component on its\n"
            "own baseline.",
            file=sys.stderr,
        )
        return 2
    if not args.retrieval_only:
        print(
            "Pass --retrieval-only. Retrieval and end-to-end metrics are supposed to be reported\n"
            "side by side, and there is no answerer yet (retrieval/answer.py is a stub), so this\n"
            "run can only fill the retrieval half. The flag exists so a half table is never\n"
            "mistaken for the whole one.",
            file=sys.stderr,
        )
        return 2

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

    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    rows: list[dict] = []
    runs: list[dict] = []
    for name, hops, direction in _plan_runs(config_names, args):
        results, described = evaluate(corpus, qs, name, k=args.k, embed_model=args.embed_model,
                                      graph_hops=hops, graph_direction=direction)
        label = name if hops is None and direction is None else f"{name} hops={hops} {direction}"
        runs.append({"config": name, "label": label, "results": results})
        print()
        print(f"── {label} ── {json.dumps(described, sort_keys=True)}")
        print(leaderboard.to_markdown(results))
        rows += _csv_rows(name, args.split, results, described, corpus)

    out_path = Path(args.results) / (args.out or "baselines.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written    {out_path}")

    # Both verdicts print, whatever either one decides. A gate that suppresses the next gate's
    # output makes the second failure invisible until the first is fixed.
    scored = {run["config"]: run["results"] for run in runs}
    return max(_report_ceiling_verdict(scored, args.k), _report_graph_verdict(runs))


def _plan_runs(config_names: list[str], args) -> list[tuple[str, int | None, str | None]]:
    """(config, hops, direction) per scoring pass. Non-graph configs are scored exactly once,
    however wide the sweep is: re-scoring BM25 seven times under seven graph settings would put
    seven identical baseline rows in the CSV and invite someone to average them."""
    planned = []
    for name in config_names:
        if name not in DIAGNOSTIC_CONFIGS:
            planned.append((name, None, None))
        elif args.graph_sweep:
            planned += [(name, hops, direction) for hops, direction in GRAPH_SWEEP]
        else:
            planned.append((name, args.graph_hops, args.graph_direction))
    return planned


def _csv_rows(config: str, split: str, results: dict, described: dict, corpus) -> list[dict]:
    shared = {
        "config": config,
        "split": split,
        # Every row records what produced it. A results file that cannot be traced to a corpus
        # hash and a chunking hash is a number without provenance (pitfall 18).
        "layers": "retrieval",
        "corpus_hash": corpus.hash(),
        "chunking_hash": corpus.chunking_hash(),
        "embed_model": described["embed_model"] or "",
        "components": "+".join(described["components"]),
        "max_seq_length": described.get("max_seq_length", ""),
        "max_passage_tokens": described.get("max_passage_tokens", ""),
        **{column: described.get(column, "") for column in
           ("graph_hops", "graph_direction", "graph_fired_rate", "graph_pool_fraction_mean")},
    }
    rows = []
    for family, row in results["families"].items():
        rows.append({**shared, "family": family, **{c: row.get(c) for c in CSV_COLUMNS
                                                    if c in row}})
    rows.append({**shared, "family": "macro", "n": results["questions_scored"],
                 **{c: results["macro"].get(c) for c in CSV_COLUMNS if c in results["macro"]}})
    return rows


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


if __name__ == "__main__":
    raise SystemExit(main())
