"""xrecall-bench: a retrieval benchmark with gold labels that are free and exact.

The corpus is generated, so every fact's provenance is known by construction — which makes
relevance labels a property of the generator rather than something anyone annotated. That is
the whole leverage of the project, and it survives only as long as gold labels come from
`corpus.relevant_passages()` and nowhere else.

Dependency-light on purpose: this must import without torch so anyone can score a retriever
against the leaderboard.
"""

__version__ = "0.1.0"
