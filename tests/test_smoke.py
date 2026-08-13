"""The six checks that carry the project's integrity.

These fail until the corresponding module is built. That is intentional — they are the
definition of done for Parts 2, 3, 4 and 9, not an afterthought.

All six are now green. The last two to land were the definition of done for steps 3 and 4:

    test_splits_share_no_entities              -> split_by_entity_cohort  (step 3)
    test_no_chunk_exceeds_model_max_seq_length -> retrieval/index.py      (step 4)

The second one is the reason this file exists rather than being a formality: it failed on its
first real run and cost the corpus a re-chunk.
"""

import pytest

from xrecall_bench import graph, questions
from xrecall_bench.corpus import Corpus, generate


def test_corpus_is_deterministic(tmp_path):
    """Same seed -> same corpus hash. Every reported number is relative to this hash, and a
    generator that drifts after labels are frozen invalidates all of them silently."""
    a = generate(seed=1, out_dir=str(tmp_path / "a"))
    b = generate(seed=1, out_dir=str(tmp_path / "b"))
    assert a.hash() == b.hash()
    assert generate(seed=2, out_dir=str(tmp_path / "c")).hash() != a.hash()


def test_corpus_files_are_byte_identical(tmp_path):
    """Stronger than the hash: the written artifacts themselves must not drift.

    `hash()` covers the units and the fact table by design, not the serialization. A change to how
    a row is written — key order, float formatting, line endings — would leave the hash stable
    while making `data/corpus/` differ between two machines, and the released benchmark is the
    files, not the hash.
    """
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    generate(seed=1, out_dir=str(a_dir))
    generate(seed=1, out_dir=str(b_dir))
    names = sorted(p.name for p in a_dir.iterdir())
    assert names == sorted(p.name for p in b_dir.iterdir())
    for name in names:
        assert (a_dir / name).read_bytes() == (b_dir / name).read_bytes(), name


def test_gold_labels_come_only_from_the_fact_table(corpus, qs):
    """The free-labels property dies the moment a gold set is written by hand, or the miner and
    the scorer grow separate copies. Assert the expansion, not a stored list."""
    for q in qs:
        expected = {p for f in q.gold_facts for p in corpus.facts[f].passage_ids}
        assert corpus.relevant_passages(q) == expected
        assert not hasattr(q, "gold_passages")  # never frozen onto the question


def test_relevance_is_fact_level_not_passage_level(corpus, qs):
    """Pitfall 2, the highest-cost silent error in the project. A fact restated in a postmortem
    and a thread must make BOTH passages relevant — strict passage-ID grading would call the
    second a miss, and the resulting noise is correlated with the thing being measured."""
    fact = next(f for f in corpus.facts.values() if len(f.passage_ids) > 1)
    q = next(q for q in qs if fact.fact_id in q.gold_facts)
    assert set(fact.passage_ids) <= corpus.relevant_passages(q)

    # And the restatement must genuinely span documents, not just two chunks of one document —
    # otherwise "fact-level relevance" is only compensating for the chunker.
    cross_doc = [
        f for f in corpus.facts.values()
        if len({p.split("#")[0] for p in f.passage_ids}) > 1
    ]
    assert len(cross_doc) > 100, f"only {len(cross_doc)} facts are stated in more than one document"


def test_provenance_is_not_frozen_to_disk(corpus_dir):
    """`Fact.passage_ids` must be derived from the chunking, never stored.

    If it were stored, the Part 2 chunking sweep — six configurations over one corpus — would be
    scoring each configuration against labels computed for a different one.
    """
    import json

    with open(f"{corpus_dir}/facts.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert rows and all("unit_ids" in r for r in rows)
    assert not any("passage_ids" in r for r in rows), "passage ids were frozen to disk"

    # Re-chunking must move the passage layout and leave the corpus identity alone. That split is
    # the whole point of the two hashes: `hash()` answers "is this the same corpus", and
    # `chunking_hash()` answers "is this the same passage layout over it".
    default = Corpus(corpus_dir)
    coarse = Corpus(corpus_dir, chunking={"size": 1024, "structure_aware": False})
    assert coarse.hash() == default.hash()
    assert coarse.chunking_hash() != default.chunking_hash()

    # And provenance must follow the re-chunking rather than dangle.
    fact_id = next(f for f, v in coarse.facts.items() if v.passage_ids)
    assert set(coarse.facts[fact_id].passage_ids) <= set(coarse.passages)


def test_splits_share_no_entities(corpus, qs):
    """A different generation seed is not a different corpus if the same service names appear.
    A fine-tuned embedding model memorises entity names ferociously — this is the single easiest
    way to report a fake 20-point gain."""
    s = questions.split_by_entity_cohort(qs, seed=1)
    tr, dv, te = (questions.entities_in(s[k]) for k in ("train", "dev", "test"))
    assert tr & te == set() and tr & dv == set() and dv & te == set()
    # A cohort split can strand a family entirely; all 8 must survive in each split.
    for k in ("train", "dev", "test"):
        assert set(questions.families_present(s[k])) == set(questions.ALL_FAMILIES)


def test_traversal_direction():
    """Dependents vs dependencies (pitfall 12). Hand-drawn three nodes: web -> api -> db, where
    the arrow means 'depends on'. Take db down and web pages; take web down and nothing does.

    Deviation from the original stub: `traverse` takes the catalog explicitly rather than reading
    module state, so this fixture is isolated from the generated 60-service graph. A module-level
    default graph would have made every traversal in the project depend on import-time mutation.
    """
    g = _three_node_graph()
    assert graph.traverse(g, "db", hops=2, direction="dependents") == {"api", "web"}
    assert graph.traverse(g, "db", hops=2, direction="dependencies") == set()
    assert graph.traverse(g, "web", hops=2, direction="dependencies") == {"api", "db"}


def test_no_chunk_exceeds_model_max_seq_length(corpus, tmp_path):
    """Silent truncation (pitfall 4): the model drops the tail of every over-long passage with
    no error and no warning, facts at the end of a runbook become unretrievable, and the loss
    curve looks perfect throughout. Re-assert on any base-model change; the limit moves.

    This is the test that already earned its keep. On its first real run it found 57 truncated
    passages, because `corpus.CHARS_PER_TOKEN` was the English-prose 4 while this corpus tokenizes
    at 2.81 — see that constant's calibration note.

    Skipped without the retrieval extra, because it needs the real tokenizer. That is the whole
    point of it: an approximation cannot check an approximation.
    """
    pytest.importorskip("sentence_transformers", reason="needs the retrieval extra")
    from retrieval.index import BASE_EMBED_MODEL, Index, IndexConfig

    idx = Index(
        corpus,
        IndexConfig(
            chunking=corpus.chunking, embed_model=BASE_EMBED_MODEL,
            use_bm25=False, cache_dir=str(tmp_path),
        ),
    )
    audit = idx.describe()
    assert audit["max_passage_tokens"] <= audit["max_seq_length"]
    assert audit["passages_checked"] == len(corpus.passages)


def _three_node_graph() -> graph.Catalog:
    """web -> api -> db, where an arrow means "depends on". Tiers are arbitrary here."""
    services = {
        name: graph.Service(
            service_id=name, team="t", tier=tier, split="train",
            rotation="t-primary", rotation_hours="24x7", repo=f"github.com/acme/{name}",
        )
        for name, tier in (("web", 1), ("api", 2), ("db", 2))
    }
    return graph.Catalog(
        services=services,
        edges=(("web", "api", "critical"), ("api", "db", "critical")),
        aliases={n: n for n in services},
    )
