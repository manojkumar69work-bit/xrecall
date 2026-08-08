"""Part 2 — generate the corpus and fact table; optionally run the chunking sweep.

Writes data/corpus/, data/questions_{train,dev,test}.jsonl, and results/corpus_hash.json.

`--chunking-sweep` runs {256,512,1024} x {0,15%} plus the structure-aware variant against the
BM25 + off-the-shelf-dense baseline and writes six rows to results/chunking.csv. Run it once,
early. Pick one, freeze it, report that it was measured. Chunk size dominates retrieval results
more than model choice does, and most projects never notice because they never varied it.

Never re-run this after training starts: a chunking change invalidates every mined negative and
every trained checkpoint.
"""

raise NotImplementedError
