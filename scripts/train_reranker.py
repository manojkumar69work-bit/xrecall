"""Part 6 — distil a cross-encoder from the teacher's listwise judgments.

A 4-6 layer MiniLM-class model (`retrieval.rerank.BASE_CROSS_ENCODER`) trained on
`data/teacher_judgments.jsonl`, reranking the top-50 from the fine-tuned bi-encoder down to
top-10. Evaluated on the ENTITY-DISJOINT test cohort, because evaluating a reranker on the
negatives it trained on is silent and inflates everything (pitfall 3).

WHAT IS IN THIS FILE TODAY, AND WHY IT STOPS HERE
------------------------------------------------
The training set. `--pairs-only` turns the judgments into weighted pairs, reports what they
contain, and writes results/rerank_pairs.{csv,md}; without it the script refuses to run and says
the loop is not written yet, rather than training something and calling it the reranker.

The split is deliberate. Every decision below changes what the model learns, none of them needs a
GPU or a collected judgment to test, and all of them are the kind of thing that produces a
plausible number when wrong. The loop is the easy half.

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

THE HOLDOUT IS BY QUESTION, NOT BY PAIR
---------------------------------------
A 10% holdout of PAIRS would put pairs from the same query on both sides of the split — the same
20 passages, the same ordering — and the pairwise accuracy it reported would be near-perfect and
meaningless. The split is therefore over question ids, hashed with sha256 so it is stable across
runs and machines (Python's `hash` is salted per process; a holdout that moves between runs is a
holdout that has already leaked).

What that holdout measures is DISTILLATION FIDELITY: does the student reproduce the teacher's
ordering on queries it did not train on. It is not a generalisation number — every judged query
comes from the train cohort, so the holdout shares entities with training. Generalisation is dev
nDCG@10 on the entity-disjoint cohort, through `eval.run_eval.evaluate`, and that is what
promotes a checkpoint. Both go in the report because they answer different questions and either
one alone is misleading.

THE NUMBER THAT SAYS WHETHER ANY OF THIS CAN WORK
-------------------------------------------------
`reordering_weight_fraction`: the share of pair weight where the teacher disagreed with the
retriever's own order. If the teacher merely re-emitted the ranking it was shown, then every pair
agrees with the bi-encoder, the best possible student reproduces the bi-encoder, and `plus_rerank`
is guaranteed to be a flat row in the ablation table — before a single step of training. The
collector already gates on whole-list echoing; this is the same question asked of the pairs that
will actually carry gradient, which is where it matters.

Usage
-----
python -m scripts.train_reranker --pairs-only
python -m scripts.train_reranker --pairs-only --judgments data/teacher_judgments.jsonl
"""

raise NotImplementedError
