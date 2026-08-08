"""Scores anything exposing `search(query, k) -> list[passage_id]`.

This is why the package ships dependency-light: someone else's retriever, in someone else's
framework, should be scorable against these gold labels without installing torch or any of the
training stack.

Gold labels come from `Corpus.relevant_passages` and metrics from `metrics.py` — the same two
imports the internal evaluator uses. There is no second scoring path.
"""

from typing import Protocol


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[str]:
        """Return passage ids, best first."""
        ...


def score(retriever: Retriever, corpus, questions, *, k: int = 20) -> dict:
    """Run a retriever over the question set and return per-family metrics.

    Per family, always — a single average is not a leaderboard entry, it is a summary of one.
    """
    raise NotImplementedError


def to_markdown(results: dict) -> str:
    """Render as the README leaderboard table."""
    raise NotImplementedError
