"""Part 9 — cost per 1k queries, self-hosted vs hosted APIs, and the crossover volume.

What is measured here and what is assumed, kept apart because they are not the same kind of
number:

MEASURED (this repo, this corpus): tokens per query and per passage, counted with the encoder's
own tokenizer over every question and every passage — that is what a hosted embedding API would
bill. Per-query compute time comes from results/ablation.csv (`plus_graph` search p95) and is a
laptop number (Apple M4, MPS), not a server number.

ASSUMED (list prices, looked up 2026-10-13, sources below): what a hosted API and a rented
instance cost. They move; the constants are the only place to change them, and the report
prints them next to the result.

The model: self-hosting is a FIXED cost — one always-on instance, whatever the volume. Hosted is
a VARIABLE cost — embedding tokens per query plus one rerank call per query. The crossover is the
daily volume at which the instance's daily cost equals the hosted bill. Below it the API is
cheaper, and the report says so rather than leading with the self-hosted number.

Two caveats the report repeats:
  - The hosted stack is not this stack. A hosted reranker is a different (and, out of domain,
    better — results/transfer.md) model. This is a cost comparison, not a quality one.
  - The instance's throughput is not measured. At the laptop's p95 a single stream serves far more
    than the crossover volume; whether a 4-vCPU CPU instance does too is an assumption until it is
    benchmarked on one.

Usage
-----
python -m scripts.cost
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.index import FT_EMBED_MODEL, query_prefix
from xrecall_bench import questions
from xrecall_bench.corpus import Corpus

# ── assumed list prices, 2026-10-13 ─────────────────────────────────────────────────────────────
EMBED_USD_PER_M_TOKENS = 0.02     # OpenAI text-embedding-3-small
RERANK_USD_PER_1K_SEARCHES = 2.00  # Cohere Rerank (one search = one query, <= 100 documents)
INSTANCE = "AWS c7g.xlarge (4 vCPU, 8 GiB), on-demand, us-east-1"
INSTANCE_USD_PER_HOUR = 0.145
SOURCES = (
    "https://costgoat.com/pricing/openai-embeddings",
    "https://www.aipricing.guru/cohere-pricing/",
    "https://instances.vantage.sh/aws/ec2/c7g.xlarge",
)

SEED = 1
COLUMNS = ("item", "value", "unit", "kind")


def measure() -> dict:
    from transformers import AutoTokenizer

    corpus = Corpus("data/corpus")
    tok = AutoTokenizer.from_pretrained(FT_EMBED_MODEL)
    splits = questions.split_by_entity_cohort(questions.generate(corpus, seed=SEED), seed=SEED)
    qs = [q for split in splits.values() for q in split]
    prefix = query_prefix(FT_EMBED_MODEL)
    q_tokens = [len(tok(prefix + q.text)["input_ids"]) for q in qs]
    p_tokens = [len(tok(p.text)["input_ids"]) for p in corpus.passages.values()]
    with open("results/ablation.csv", encoding="utf-8") as fh:
        p95 = next(float(r["search_p95_ms"]) for r in csv.DictReader(fh)
                   if r["config"] == "plus_graph" and r["family"] == "macro")
    return {"queries": len(qs), "query_tokens_mean": sum(q_tokens) / len(q_tokens),
            "passages": len(p_tokens), "corpus_tokens": sum(p_tokens), "search_p95_ms": p95}


def model(m: dict) -> list[dict]:
    embed_per_query = m["query_tokens_mean"] * EMBED_USD_PER_M_TOKENS / 1e6
    rerank_per_query = RERANK_USD_PER_1K_SEARCHES / 1000
    hosted_per_query = embed_per_query + rerank_per_query
    instance_per_day = INSTANCE_USD_PER_HOUR * 24
    crossover = instance_per_day / hosted_per_query
    laptop_capacity = 86_400 / (m["search_p95_ms"] / 1000)
    rows = [
        ("queries measured", m["queries"], "questions", "measured"),
        ("query tokens, mean (with bge prefix)", round(m["query_tokens_mean"], 1), "tokens",
         "measured"),
        ("corpus tokens", m["corpus_tokens"], "tokens", "measured"),
        ("final-stack search p95 (laptop, MPS)", m["search_p95_ms"], "ms", "measured"),
        ("hosted: embed one query", round(embed_per_query, 8), "USD", "derived"),
        ("hosted: rerank one query", rerank_per_query, "USD", "assumed price"),
        ("hosted: per 1k queries", round(1000 * hosted_per_query, 4), "USD", "derived"),
        ("hosted: embed the whole corpus once", round(m["corpus_tokens"] * EMBED_USD_PER_M_TOKENS
                                                      / 1e6, 4), "USD", "derived"),
        (f"self-hosted: {INSTANCE}", INSTANCE_USD_PER_HOUR, "USD/hour", "assumed price"),
        ("self-hosted: per day, any volume", round(instance_per_day, 2), "USD/day", "derived"),
        ("self-hosted: per 1k queries at the crossover", round(1000 * hosted_per_query, 4), "USD",
         "derived"),
        ("crossover volume", round(crossover), "queries/day", "derived"),
        ("single-stream capacity at laptop p95", round(laptop_capacity), "queries/day",
         "derived — laptop, not the instance"),
    ]
    return [dict(zip(COLUMNS, r)) for r in rows]


def main() -> int:
    rows = model(measure())
    out = Path("results")
    with (out / "cost.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    by = {r["item"]: r["value"] for r in rows}
    lines = ["# Cost and crossover (Part 9)", "",
             "| item | value | unit | kind |", "|---|---|---|---|",
             *[f"| {r['item']} | {r['value']} | {r['unit']} | {r['kind']} |" for r in rows], "",
             (f"Self-hosting is cheaper above **{by['crossover volume']:,} queries/day**; below "
              "that the hosted APIs are. The hosted bill is almost entirely the rerank call — the "
              "embedding is a rounding error."), "",
             ("Not like for like: the hosted reranker is a different model, and the instance's "
              "throughput was not benchmarked. Prices are list prices looked up 2026-10-13:"), "",
             *[f"- {s}" for s in SOURCES]]
    (out / "cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in rows:
        print(f"  {r['item']:<52} {r['value']:>14} {r['unit']}")
    print("written    results/cost.csv, results/cost.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
