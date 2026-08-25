"""The graph layer: traversal direction, acyclicity, cohort containment, entity linking.

The direction tests use hand-drawn graphs on purpose. Testing traversal against the generated
60-service fleet would be testing the generator's output against itself — if `build_catalog` and
`traverse` disagreed about what an edge means, both would be wrong in the same direction and every
assertion would pass.
"""

from __future__ import annotations

from itertools import pairwise
from random import Random

import pytest

from xrecall_bench import graph


def _chain(*names: str, split: str = "train") -> graph.Catalog:
    """`_chain("web", "api", "db")` -> web depends on api depends on db."""
    services = {
        n: graph.Service(service_id=n, team="t", tier=1 if i == 0 else 2, split=split,
                         rotation="t-primary", rotation_hours="24x7", repo=f"r/{n}")
        for i, n in enumerate(names)
    }
    edges = tuple((a, b, "critical") for a, b in pairwise(names))
    return graph.Catalog(services=services, edges=edges, aliases={n: n for n in services})


# ── direction ─────────────────────────────────────────────────────────────────────────────

def test_dependents_walk_downstream():
    """"Who breaks if this goes down." db is the bottom of the chain, so everything above breaks."""
    g = _chain("web", "api", "db")
    assert graph.traverse(g, "db", hops=1, direction="dependents") == {"api"}
    assert graph.traverse(g, "db", hops=2, direction="dependents") == {"api", "web"}
    assert graph.traverse(g, "web", hops=9, direction="dependents") == set()


def test_dependencies_walk_upstream():
    """"What this needs to stay up." The exact mirror, and the pair that pitfall 12 confuses."""
    g = _chain("web", "api", "db")
    assert graph.traverse(g, "web", hops=1, direction="dependencies") == {"api"}
    assert graph.traverse(g, "web", hops=2, direction="dependencies") == {"api", "db"}
    assert graph.traverse(g, "db", hops=9, direction="dependencies") == set()


def test_hop_limit_is_respected():
    """A four-node chain must not deliver the fourth node at two hops.

    Without this, an off-by-one in the frontier loop turns every `hops=2` question into an
    unbounded reachability query — which still returns plausible answers, just bigger ones.
    """
    g = _chain("a", "b", "c", "d")
    assert graph.traverse(g, "d", hops=1, direction="dependents") == {"c"}
    assert graph.traverse(g, "d", hops=2, direction="dependents") == {"c", "b"}
    assert graph.traverse(g, "d", hops=3, direction="dependents") == {"c", "b", "a"}


def test_start_node_is_never_in_its_own_result():
    """Family 3's answer is "which OTHER services are affected"; including the source would make
    every blast-radius answer wrong by exactly one element, in a way that looks like a rounding
    difference rather than a bug."""
    g = _chain("web", "api", "db")
    for direction in graph.DIRECTIONS:
        for node in ("web", "api", "db"):
            assert node not in graph.traverse(g, node, hops=5, direction=direction)


def test_diamond_does_not_double_count():
    """top depends on left and right, both depend on bottom. Two paths, one answer set."""
    services = {
        n: graph.Service(service_id=n, team="t", tier=2, split="train", rotation="t-primary",
                         rotation_hours="24x7", repo=f"r/{n}")
        for n in ("top", "left", "right", "bottom")
    }
    g = graph.Catalog(
        services=services,
        edges=(("top", "left", "critical"), ("top", "right", "critical"),
               ("left", "bottom", "critical"), ("right", "bottom", "critical")),
        aliases={n: n for n in services},
    )
    assert graph.traverse(g, "bottom", hops=2, direction="dependents") == {"left", "right", "top"}
    assert graph.traverse(g, "top", hops=2, direction="dependencies") == {"left", "right", "bottom"}


def test_unknown_direction_and_service_are_errors():
    """Silent tolerance here would be the worst outcome: a typo'd direction defaulting to one of
    the two would produce a complete, wrong family-3 gold set."""
    g = _chain("web", "api")
    with pytest.raises(ValueError):
        graph.traverse(g, "web", hops=1, direction="upstream")
    with pytest.raises(KeyError):
        graph.traverse(g, "nope", hops=1, direction="dependents")


# ── the generated fleet ───────────────────────────────────────────────────────────────────

def test_generated_catalog_is_a_dag():
    """X-World's cross-team rule closes a cycle in every split (see graph.py's docstring). This is
    the assertion that stops the same shape being inherited here, where two-hop traversal would
    turn a cyclic cohort into "every service in the cohort"."""
    graph.build_catalog(Random(1)).assert_acyclic()


def test_no_dependency_crosses_a_cohort():
    graph.build_catalog(Random(1)).assert_edges_within_split()


def test_cohorts_are_large_enough_to_be_measurable():
    """Every cohort needs at least two teams: cross-team paging and downstream blast radius are
    undefined in a one-team cohort, which would strand families 3 and 6."""
    cat = graph.build_catalog(Random(1))
    for split in graph.SPLITS:
        ids = cat.ids(split=split)
        teams = {cat.services[s].team for s in ids}
        assert len(teams) >= 2, f"{split} has {len(teams)} team(s)"
        assert any(cat.tier_of(s) == 1 for s in ids), f"{split} has no tier-1 service"


def test_every_cohort_has_genuine_two_hop_questions():
    """Family 3 is only a multi-hop family where the two-hop answer differs from the one-hop one.
    If a cohort has none, the family degenerates to a lookup in that split and the ablation's
    graph row cannot move."""
    cat = graph.build_catalog(Random(1))
    for split in graph.SPLITS:
        genuine = [
            s for s in cat.ids(split=split)
            if graph.tier_filtered(cat, graph.traverse(cat, s, hops=2, direction="dependents"), 1)
            != graph.tier_filtered(cat, graph.traverse(cat, s, hops=1, direction="dependents"), 1)
        ]
        assert len(genuine) >= 4, f"{split} has only {len(genuine)} genuine two-hop sources"


# ── entity linking ────────────────────────────────────────────────────────────────────────

def test_aliases_are_unambiguous():
    """An alias resolving to two services would put wrong entities in the cohort split and wrong
    services in family 3's traversal. `build_aliases` raises rather than picking one."""
    cat = graph.build_catalog(Random(1))
    for alias, sid in cat.aliases.items():
        assert graph.link_entities(f"looking at {alias} now", cat) == [sid]


def test_bare_team_name_is_not_an_alias():
    """"payments" names five services. Resolving it to one of them would be a coin flip recorded
    as an entity link."""
    cat = graph.build_catalog(Random(1))
    assert graph.link_entities("something is wrong with payments today", cat) == []


def test_linking_respects_token_boundaries():
    """Without a boundary check, "payapi" matches inside "payapiv2" and the linker invents an
    entity the passage never named."""
    cat = graph.build_catalog(Random(1))
    assert graph.link_entities("payments-api is down", cat) == ["payments-api"]
    assert "payments-api" not in graph.link_entities("payments-api-canary is down", cat)
    assert graph.link_entities("see payapiv2 for details", cat) == []


def test_longest_alias_wins():
    """"payments-api" must not resolve as the shorter "payments-a…" form of anything else."""
    cat = graph.build_catalog(Random(1))
    linked = graph.link_entities("svc-payments-api and pay-worker", cat)
    assert linked == ["payments-api", "payments-worker"]


def test_linker_agrees_with_the_generator(corpus):
    """The generator records which entities it wrote into each unit; the linker resolves them back
    out of the text. These must agree exactly.

    This is a self-consistency check between the writer and the reader, NOT evidence the linker
    works on real prose — that number comes from a hand-checked sample and is reported separately.
    Its value is catching generator bugs, and it has already earned its place twice: it found
    postmortem sections declaring a service their text never mentioned, and a standalone
    escalation passage that never named the service it was the escalation path for.
    """
    pred = {pid: p.entity_ids for pid, p in corpus.passages.items()}
    gold = {
        pid: sorted({e for uid in p.unit_ids for e in corpus.units[uid].entity_ids})
        for pid, p in corpus.passages.items()
    }
    precision, recall, _ = graph.linking_prf(pred, gold)
    assert (precision, recall) == (1.0, 1.0)


# ── traversal-augmented retrieval: the restricted pool ────────────────────────────────────
#
# Hand-drawn graphs again, and hand-written passage links, for the reason at the top of this file:
# a pool built from the generated fleet and checked against the generated fleet would agree with
# itself no matter which way the edges pointed.


def _links(**by_passage: list[str]) -> graph.PassageIndex:
    """`_links(p1=["web"], p2=[])` -> the prepared passage index `traversal_augmented` consumes."""
    return graph.build_passage_index(by_passage)


def test_seeds_come_out_of_the_question_text():
    """The one shortcut that must never be taken: seeding from a question's label field. Family 3
    stores the traversal result in `Question.entity_ids`, so a layer seeded from it would be
    reading the gold answer. Only the prose is an input."""
    g = _chain("web", "api", "db")
    index = _links(p_web=["web"], p_api=["api"], p_db=["db"])
    t = graph.traversal_augmented(g, "api is degraded, what does it need?", index, hops=1)
    assert t.seeds == ("api",)
    assert "p_api" in t.passage_ids


def test_the_named_service_is_in_its_own_pool():
    """Family 4's whole mechanism. The question names one service and the distractors are the
    other services' near-identical changelog entries, so restricting to the named entity IS the
    win — dropping the seed to report "only what traversal added" would delete it."""
    g = _chain("web", "api", "db")
    index = _links(p_api_change=["api"], p_web_change=["web"], p_db_change=["db"])
    t = graph.traversal_augmented(g, "what changed on api last week?", index, hops=0)
    assert t.reached == ()
    assert t.passage_ids == frozenset({"p_api_change"})


def test_both_directions_is_the_union_of_the_two_walks():
    """The default, and it is a refusal to key off the question templates. From the middle of a
    chain, "both" must reach the dependent above and the dependency below."""
    g = _chain("web", "api", "db")
    index = _links(p_web=["web"], p_api=["api"], p_db=["db"])
    up = graph.traversal_augmented(g, "api", index, hops=1, direction="dependencies")
    down = graph.traversal_augmented(g, "api", index, hops=1, direction="dependents")
    both = graph.traversal_augmented(g, "api", index, hops=1, direction="both")
    assert up.reached == ("db",) and down.reached == ("web",)
    assert set(both.reached) == {"db", "web"}
    assert both.passage_ids == up.passage_ids | down.passage_ids


def test_the_hop_budget_bounds_the_pool():
    """A four-node chain must not deliver the fourth node's passages at two hops. Without the
    bound every graph question becomes an unbounded reachability query, which still returns
    plausible pools — just bigger ones, until the restriction restricts nothing."""
    g = _chain("a", "b", "c", "d")
    index = _links(pa=["a"], pb=["b"], pc=["c"], pd=["d"])
    reached = {
        hops: graph.traversal_augmented(g, "d is degraded", index, hops=hops,
                                        direction="dependents").passage_ids
        for hops in (1, 2, 3)
    }
    assert reached[1] == {"pd", "pc"}
    assert reached[2] == {"pd", "pc", "pb"}
    assert reached[3] == {"pd", "pc", "pb", "pa"}


def test_a_passage_that_names_no_service_is_in_every_pool():
    """A clause about what the paging policy requires is not about the WRONG entity — it is about
    no entity, and it is equally relevant to whichever one the question named. Restricting it away
    is a category error, and a measured one: it cost family 3, whose gold set includes exactly
    such a clause, 0.034 nDCG@10 against the flat baseline it was supposed to beat."""
    g = _chain("web", "api", "db")
    index = _links(p_api=["api"], p_db=["db"], p_policy=[])
    t = graph.traversal_augmented(g, "api", index, hops=0)
    assert t.passage_ids == frozenset({"p_api", "p_policy"})


def test_no_seeds_means_no_pool_not_a_pool_of_policy_clauses():
    """The most destructive possible reading of the no-op: a question that names no service
    narrowing the corpus to its handful of entity-agnostic passages. With nothing traversed there
    is no restriction to apply at all."""
    g = _chain("web", "api", "db")
    t = graph.traversal_augmented(g, "what does the freeze policy require?",
                                  _links(p_api=["api"], p_policy=[]))
    assert not t.passage_ids


def test_a_question_naming_no_service_restricts_nothing():
    """Policy questions and family 8's nonexistent-entity mode name no service. An empty pool is
    the correct answer, and the caller has to read it as a no-op — treating it as an empty
    candidate list would make the graph config retrieve nothing on those questions."""
    g = _chain("web", "api", "db")
    t = graph.traversal_augmented(g, "what does the change freeze policy require?",
                                  _links(p=["web"]))
    assert t.seeds == () and t.reached == () and not t.passage_ids
    assert not t


def test_a_passage_linked_to_another_service_stays_out():
    g = _chain("web", "api", "db")
    index = _links(p_api=["api"], p_other=["db"])
    t = graph.traversal_augmented(g, "api", index, hops=1, direction="dependents")
    assert t.passage_ids == frozenset({"p_api"})


def test_a_bad_direction_or_hop_count_is_an_error():
    """Same argument as `traverse`: a typo'd direction quietly defaulting to one of them is the
    silent version of pitfall 12."""
    g = _chain("web", "api", "db")
    with pytest.raises(ValueError, match="direction"):
        graph.traversal_augmented(g, "api", {}, direction="upstream")
    with pytest.raises(ValueError, match="hops"):
        graph.traversal_augmented(g, "api", {}, hops=-1)


def test_the_passage_index_is_deterministic_and_complete():
    forward = {"p2": ["api", "db"], "p1": ["db"], "p0": []}
    built = graph.build_passage_index(forward)
    assert built.by_entity == {"api": ["p2"], "db": ["p1", "p2"]}   # sorted, not insertion order
    assert built.entity_agnostic == frozenset({"p0"})
