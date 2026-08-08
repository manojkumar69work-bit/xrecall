"""Part 5 — hard-negative mining with an exact false-negative filter.

For each training question:
  1. top-50 from the BASELINE HYBRID retriever — not from the model about to be trained.
     Mining with the model you're training teaches it its own blind spots and gains collapse
     after epoch one (pitfall 7).
  2. drop everything in the gold set.
  3. drop everything whose linked facts overlap the gold facts. This is the exact
     false-negative filter provenance buys, and it uses `Corpus.relevant_passages` — the SAME
     function the evaluator uses. If mining excludes by fact overlap while eval scores by
     passage ID, training and grading run on different definitions of relevance and the
     reported delta measures their disagreement (pitfall 8, the training-side twin of pitfall 2).
  4. keep 8-16 as negatives.

LOG THE FRACTION DROPPED AS FALSE NEGATIVES. It is usually 10-30%, it goes in
results/negatives.csv, and it is the number that makes an interviewer sit up — everyone who has
done this without labels knows it is a real problem and has no idea what their rate was.

Writes data/negatives.jsonl (+ the false-negative log).
"""

raise NotImplementedError
