"""Part 10 — back X-World's `search_runbooks` with X-Recall and re-run its frozen eval.

Four retrieval conditions, X-World task success and unsafe writes for each:

    none (policies in the system prompt) | BM25 | X-Recall final stack | oracle (gold injected)

The oracle row is the ceiling: it decomposes the agent's remaining error into retrieval versus
reasoning. "N points of the gap are retrieval, M are the policy model" is a rare thing for a
candidate to be able to state, and it is available only because both halves were built.

RUN THE TWO CONTROLS AND REPORT THEM, NOT JUST THE FINAL ROW.
X-World's student was SFT'd on tool results in one specific shape; swapping the backend moves
that distribution out from under a behavior-cloned model, and it can regress even when
retrieval got strictly better (pitfall 17).

  1. format-only  — old retriever's results, re-serialized into the new format. Any drop here
                    is pure interface mismatch, zero retrieval difference by construction.
  2. content-only — new retriever's results, serialized in the old format. Any drop here is
                    genuinely about which passages came back.
  3. if (1) shows the drop: normalize the serializer. One function —
     `retrieval/answer.py:serialize_results` — imported by both the trajectory collector and the
     live tool. Cheap fix, usually sufficient.
  4. if the mismatch survives normalization: a lightweight round-2 SFT on trajectories collected
     with the new retriever active. That is X-World Part 10's flywheel with a different trigger,
     so the machinery already exists — and "I re-trained the agent against the new retrieval
     distribution and recovered N points" is a better story than a clean bridge table.

A bridge table where every number went up reads as less honest than one showing an interface
regression that was diagnosed and fixed.

Writes results/xworld_bridge.csv.
"""

raise NotImplementedError
