"""Scores anything exposing `search(query, k) -> list[passage_id]`.

This is why the package ships dependency-light: someone else's retriever, in someone else's
framework, should be scorable against these gold labels without installing torch or any of the
training stack.

Gold labels come from `Corpus.relevant_passages` and metrics from `metrics.py` — the same two
imports the internal evaluator uses. There is no second scoring path.
"""

from statistics import mean, median
from typing import Protocol

from . import metrics


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[str]:
        """Return passage ids, best first."""
        ...


def score(retriever: Retriever, corpus, questions, *, k: int = 20) -> dict:
    """Run a retriever over the question set and return per-family metrics.

    Per family, always — a single average is not a leaderboard entry, it is a summary of one.

    Questions with an empty gold set (family 8, unanswerable) are excluded from retrieval metrics
    and counted separately: they are scored by `metrics.abstention_prf`, and folding them in here
    would drag every average down by however many of them the split happens to contain.
    """
    # How deep this scoring run asks the retriever to go. Not the retriever's internal candidate
    # depth before fusion — that belongs to the retriever and appears in its own describe().
    depth = max(k, max(metrics.RECALL_KS))
    per_family: dict[str, list[dict]] = {}
    gold_sizes: dict[str, list[int]] = {}
    excluded: dict[str, int] = {}

    for question in questions:
        family = question.family
        gold = corpus.relevant_passages(question)
        if not gold:
            excluded[family] = excluded.get(family, 0) + 1
            continue
        retrieved = retriever.search(question.text, depth)
        gains = {pid: corpus.fact_coverage(pid, question) for pid in gold}
        per_family.setdefault(family, []).append(
            {
                **{f"recall@{n}": metrics.recall_at_k(retrieved, gold, n) for n in metrics.RECALL_KS},
                f"precision@{k}": metrics.precision_at_k(retrieved, gold, k),
                "ndcg@10": metrics.ndcg_at_k(retrieved, gains, 10),
                "mrr": metrics.mrr(retrieved, gold),
            }
        )
        gold_sizes.setdefault(family, []).append(len(gold))

    families = {}
    for family in sorted(per_family):
        rows = per_family[family]
        sizes = gold_sizes[family]
        families[family] = {
            "n": len(rows),
            **{name: mean(row[name] for row in rows) for name in rows[0]},
            # Reported next to recall@k because a family whose gold set exceeds k is unwinnable at
            # that k, and without this the ceiling reads as a model failure.
            "gold_size_mean": mean(sizes),
            "gold_size_median": median(sizes),
            "gold_size_max": max(sizes),
            "gold_exceeds_k_pct": 100.0 * sum(1 for s in sizes if s > k) / len(sizes),
        }

    metric_names = [name for name in next(iter(families.values()))] if families else []
    macro = {
        name: mean(families[f][name] for f in families)
        for name in metric_names
        if name != "n"
    }
    return {
        "k": k,
        "scored_depth": depth,
        "families": families,
        # Macro over families, not micro over questions: family sizes differ by 2x across the
        # split, and a micro average would silently weight the result toward whichever family the
        # generator happened to produce most of.
        "macro": macro,
        "questions_scored": sum(f["n"] for f in families.values()),
        "excluded_empty_gold": excluded,
    }


COLUMNS = ("n", "recall@1", "recall@5", "recall@20", "ndcg@10", "mrr", "gold_size_mean")


def to_markdown(results: dict) -> str:
    """Render as the README leaderboard table."""
    k = results["k"]
    header = "| Family | " + " | ".join(COLUMNS) + " |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 1)]
    for family, row in results["families"].items():
        lines.append("| `" + family + "` | " + " | ".join(_cell(row, c) for c in COLUMNS) + " |")
    macro = results["macro"]
    lines.append(
        "| **macro** | "
        + " | ".join("—" if c == "n" else _cell(macro, c) for c in COLUMNS)
        + " |"
    )
    excluded = sum(results["excluded_empty_gold"].values())
    if excluded:
        lines.append("")
        lines.append(
            f"{excluded} question(s) with an empty gold set excluded from retrieval metrics "
            f"({', '.join(f'{fam}: {n}' for fam, n in sorted(results['excluded_empty_gold'].items()))})"
            " — scored by abstention instead."
        )
    lines.append("")
    lines.append("k = {}, scored to depth {}.".format(k, results["scored_depth"]))
    return "\n".join(lines) + "\n"


def _cell(row: dict, column: str) -> str:
    value = row.get(column)
    if value is None:
        return "—"
    if column == "n":
        return str(int(value))
    return f"{value:.3f}"
