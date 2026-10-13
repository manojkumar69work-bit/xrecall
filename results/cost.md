# Cost and crossover (Part 9)

| item | value | unit | kind |
|---|---|---|---|
| queries measured | 1125 | questions | measured |
| query tokens, mean (with bge prefix) | 37.9 | tokens | measured |
| corpus tokens | 512301 | tokens | measured |
| final-stack search p95 (laptop, MPS) | 148.65 | ms | measured |
| hosted: embed one query | 7.6e-07 | USD | derived |
| hosted: rerank one query | 0.002 | USD | assumed price |
| hosted: per 1k queries | 2.0008 | USD | derived |
| hosted: embed the whole corpus once | 0.0102 | USD | derived |
| self-hosted: AWS c7g.xlarge (4 vCPU, 8 GiB), on-demand, us-east-1 | 0.145 | USD/hour | assumed price |
| self-hosted: per day, any volume | 3.48 | USD/day | derived |
| self-hosted: per 1k queries at the crossover | 2.0008 | USD | derived |
| crossover volume | 1739 | queries/day | derived |
| single-stream capacity at laptop p95 | 581231 | queries/day | derived — laptop, not the instance |

Self-hosting is cheaper above **1,739 queries/day**; below that the hosted APIs are. The hosted bill is almost entirely the rerank call — the embedding is a rounding error.

Not like for like: the hosted reranker is a different model, and the instance's throughput was not benchmarked. Prices are list prices looked up 2026-10-13:

- https://costgoat.com/pricing/openai-embeddings
- https://www.aipricing.guru/cohere-pricing/
- https://instances.vantage.sh/aws/ec2/c7g.xlarge
