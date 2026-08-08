"""The six checks that carry the project's integrity.

These fail until the corresponding module is built. That is intentional — they are the
definition of done for Parts 2, 3, 4 and 9, not an afterthought.
"""

import pytest

from retrieval.index import Index, IndexConfig
from xrecall_bench import graph, questions
from xrecall_bench.corpus import Corpus, generate


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_corpus_is_deterministic():
    """Same seed -> same corpus hash. Every reported number is relative to this hash, and a
    generator that drifts after labels are frozen invalidates all of them silently."""
    a = generate(seed=1, out_dir=tmp())
    b = generate(seed=1, out_dir=tmp())
    assert a.hash() == b.hash()
    assert generate(seed=2, out_dir=tmp()).hash() != a.hash()


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_gold_labels_come_only_from_the_fact_table():
    """The free-labels property dies the moment a gold set is written by hand, or the miner and
    the scorer grow separate copies. Assert the expansion, not a stored list."""
    c = Corpus(tmp())
    for q in questions.generate(c, seed=1):
        expected = {p for f in q.gold_facts for p in c.facts[f].passage_ids}
        assert c.relevant_passages(q) == expected
        assert not hasattr(q, "gold_passages")  # never frozen onto the question


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_relevance_is_fact_level_not_passage_level():
    """Pitfall 2, the highest-cost silent error in the project. A fact restated in a postmortem
    and a thread must make BOTH passages relevant — strict passage-ID grading would call the
    second a miss, and the resulting noise is correlated with the thing being measured."""
    c = Corpus(tmp())
    fact = next(f for f in c.facts.values() if len(f.passage_ids) > 1)
    q = next(q for q in questions.generate(c, seed=1) if fact.fact_id in q.gold_facts)
    assert set(fact.passage_ids) <= c.relevant_passages(q)


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_splits_share_no_entities():
    """A different generation seed is not a different corpus if the same service names appear.
    A fine-tuned embedding model memorises entity names ferociously — this is the single easiest
    way to report a fake 20-point gain."""
    qs = questions.generate(Corpus(tmp()), seed=1)
    s = questions.split_by_entity_cohort(qs, seed=1)
    tr, dv, te = (questions.entities_in(s[k]) for k in ("train", "dev", "test"))
    assert tr & te == set() and tr & dv == set() and dv & te == set()
    # A cohort split can strand a family entirely; all 8 must survive in each split.
    for k in ("train", "dev", "test"):
        assert set(questions.families_present(s[k])) == set(questions.ALL_FAMILIES)


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_traversal_direction():
    """Dependents vs dependencies (pitfall 12). Hand-drawn three nodes: web -> api -> db, where
    the arrow means 'depends on'. Take db down and web pages; take web down and nothing does."""
    g = graph  # a -> b means "a depends on b"
    assert g.traverse("db", hops=2, direction="dependents") == {"api", "web"}
    assert g.traverse("db", hops=2, direction="dependencies") == set()
    assert g.traverse("web", hops=2, direction="dependencies") == {"api", "db"}


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_no_chunk_exceeds_model_max_seq_length():
    """Silent truncation (pitfall 4): the model drops the tail of every over-long passage with
    no error and no warning, facts at the end of a runbook become unretrievable, and the loss
    curve looks perfect throughout. Re-assert on any base-model change; the limit moves."""
    idx = Index(Corpus(tmp()), IndexConfig(chunking=frozen_chunking(), embed_model=BASE_MODEL))
    idx._assert_no_truncation()


# ── helpers to implement alongside the modules above ──────────────────────────────────────
BASE_MODEL = "TBD — pick in Part 5, and use the SAME checkpoint for the baseline and the fine-tune"


def tmp(): raise NotImplementedError
def frozen_chunking(): raise NotImplementedError
