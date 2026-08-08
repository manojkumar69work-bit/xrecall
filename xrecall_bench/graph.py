"""The service dependency DAG, entity linking, and traversal-augmented retrieval.

Honest framing, and it belongs in the README too: this is NOT a GraphRAG reimplementation and
should not be called one. It is structured filtering plus traversal over a graph that already
exists in `services.json`, and it helps on exactly two families. The per-family ablation showing
where it does nothing is worth more than a bigger average — if it moves all eight families,
there is a leak.
"""

# --------------------------------------------------------------------------------------
# Entity linking — a dictionary match plus an alias table. Not an NER model. Do not
# over-engineer it; the thread generator introduces the abbreviations, so the alias table is
# generated alongside them and is exact by construction.
#
# Still report linking precision/recall on a hand-checked sample of 100 passages, so the
# number exists when someone asks.
# --------------------------------------------------------------------------------------

LINKING_SAMPLE_SIZE = 100


def link_entities(passage_text: str, catalog, aliases) -> list[str]:
    """Resolve entity mentions in a passage against the service catalog."""
    raise NotImplementedError


def linking_prf(sample, hand_labels) -> tuple[float, float, float]:
    raise NotImplementedError


# --------------------------------------------------------------------------------------
# Traversal
# --------------------------------------------------------------------------------------

def traverse(service_id: str, *, hops: int, direction: str) -> set[str]:
    """Walk the dependency DAG.

    `direction` is "dependents" (who breaks if this goes down) or "dependencies" (what this
    needs to stay up). Getting it backwards is pitfall 12 and it is the classic bug in this
    layer — it produces plausible, wrong, and stable multi-hop numbers.

    Write the three-node hand-drawn test in tests/test_graph.py before trusting a single
    multi-hop result.
    """
    raise NotImplementedError


def traversal_augmented(query, flat_results: list[str], *, hops: int = 2) -> list[str]:
    """Families 3 and 4: resolve the question's entities, traverse, then retrieve restricted to
    passages linked to the traversed set — union'd with the flat retrieval result.

    The union matters: restriction alone throws away everything the graph didn't reach, which
    is most of the corpus and sometimes the answer.
    """
    raise NotImplementedError
