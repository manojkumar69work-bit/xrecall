"""Part 6 — collect teacher relevance judgments. Adapted from X-World's collect_teacher.py.

For ~2-3k training queries, take the top-20 from the fine-tuned bi-encoder and have the teacher
rank them. Two options — pick one and report which:

  - pointwise: 0-3 relevance per pair. Simple, more API calls, noisier.
  - listwise:  an ordering of the 20. Fewer calls, stronger signal, and the more defensible
               choice. Train against the ordering with a RankNet-style pairwise loss.

THE GOLD-AGREEMENT CHECK RUNS FIRST, ON 100 QUERIES, BEFORE ANY MONEY IS SPENT.
The right answer for these queries is already known — so measure the teacher's agreement with
ground truth. If the teacher disagrees with the gold labels more than ~10% of the time, one of
the two is wrong, and finding out which is a better use of a day than distilling noise. The
check is free and almost nobody does it (pitfall 16). The agreement rate is a reported number.

Cache aggressively; measure per-query cost on 50 queries before the full run. Budget ~$10-20.

Writes data/teacher_judgments.jsonl and results/teacher_agreement.csv.
"""

raise NotImplementedError
