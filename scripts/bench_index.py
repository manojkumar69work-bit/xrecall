"""Part 9 — ANN index sweep and the compression funnel.

INDEX SWEEP: exact (flat) vs HNSW at {M=16,32} x {efConstruction=200,400} x {efSearch=32,64,128}.
Report recall-vs-exact, p95, index build time, and memory. The point is that ANN recall is a
TUNABLE LOSS, not a free speedup — most people quote HNSW latency having never measured what it
dropped.

Do not omit efConstruction. It governs how thoroughly the graph is built and is paid once at
index time rather than per query. A graph built at efConstruction=40 has a recall ceiling NO
efSearch value can recover: sweep efSearch to 512, watch latency triple, see recall plateau
below exact, and conclude ANN is worse than it is. The failure looks identical to a bad model
(pitfall 14). Report build time alongside, since that is what high efConstruction actually costs.

COMPRESSION FUNNEL — staged, not a swap. What the funnel protects is the cross-encoder, which is
a real forward pass per candidate. Stages 2 and 3 rescore against vectors already resident in
memory — no model forward pass — which is why the funnel is cheap and the naive version is not.

    stage 1  binary        Hamming       corpus -> 250
    stage 2  int8          dot product      250 -> 100
    stage 3  fp32          cosine           100 -> 50
    stage 4  cross-encoder    -              50 -> 10

Report recall AND cumulative latency at EVERY stage, not just at the end. The per-stage table is
the entire value of this section: it shows which stage is actually losing recall. If the base
model supports Matryoshka embeddings, truncated dimensions slot in as an early stage or replace
stage 2 outright.

Widths above are already scaled down from the web-scale sizing in the spec, on purpose. At
8-12k passages flat exact search runs in single-digit ms and none of this is load-bearing —
the README says so plainly. Claiming to have optimized a bottleneck that does not exist at this
scale is the fastest way to lose a reviewer's trust for every other number in the file.

COST: per-1k-queries for this stack vs hosted embedding + hosted reranker APIs, with the
crossover volume. Self-hosting wins above N queries/day; below that the API is cheaper and the
README should say so.

Writes results/index_sweep.csv, results/funnel.csv, results/cost.csv.
"""

raise NotImplementedError
