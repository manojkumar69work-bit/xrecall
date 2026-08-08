"""Generation, citation extraction, abstention — and the serializer both systems share.

Every answer cites passage IDs. That is not a UI nicety: citation precision/recall and the
unsupported-claim rate are computed against those IDs, and for the structured families the
strict version is computable from the fact table with no judge involved.
"""


def answer(question: str, passages: list[str]) -> dict:
    """Return {answer, cited_passage_ids, abstained: bool}."""
    raise NotImplementedError


def should_abstain(question: str, passages: list[str], threshold: float) -> bool:
    """Family 8 — knowing the corpus does not contain the answer.

    The threshold is tuned on DEV and reported on TEST, once (pitfall 13). Report abstention
    P/R with the false-abstain rate on families 1-7, or the number means nothing.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------------------
# THE SERIALIZER (Part 10)
#
# One formatting function, imported by both the X-World trajectory collector and the live
# `search_runbooks` tool — exactly as `distill/prompt.py` is the single template in X-World.
#
# Why it lives here: X-World's student was behavior-cloned on tool results in one specific
# shape — a particular header format, ordering, and passage length. Swapping in this retriever
# changes that shape (structure-aware chunk boundaries, reranked ordering, different result
# count) and the student can regress EVEN WHEN RETRIEVAL GOT STRICTLY BETTER. Read as "my
# retriever made the agent worse", it costs a week of debugging retrieval quality that was
# never the problem.
# --------------------------------------------------------------------------------------

def serialize_results(passages: list[str], *, style: str = "xworld_v1") -> str:
    """Format retrieval results for consumption by an agent's tool-result channel.

    `style` exists so the Part 10 controls are runnable by construction:
      - format-only control: old retriever's results, new format -> any drop is pure interface
        mismatch, zero retrieval difference.
      - content-only control: new retriever's results, old format -> any drop is genuinely
        about which passages came back.

    Run both before touching the retriever.
    """
    raise NotImplementedError
