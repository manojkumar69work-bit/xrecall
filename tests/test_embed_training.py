"""The bi-encoder fine-tune (Part 5, step 6).

Three claims are defended here, and none of them is "the model got better" — that is what
`results/embed_training.csv` is for, and it costs a GPU-hour to re-derive.

The first is the batching rule. `make mine` spent a candidate-depth-50 retrieval pass per question
removing passages that restate a gold fact from the negatives, because training against them tells
the model a correct answer is wrong. In-batch negatives can put every one of them straight back: in
an InfoNCE batch the other rows *are* the negatives, so two rows with overlapping gold sets label
each other irrelevant. That failure is invisible — the loss curve looks better, not worse, because
the task got easier to overfit — so it is pinned by a test rather than trusted to a comment.

The second is that a `*_ft` row can never be produced by anything but a real fine-tune. Both ways of
getting that wrong (a missing checkpoint silently falling back to the base, a base checkpoint passed
under an `_ft` name) yield a plausible table that says fine-tuning did nothing.

The third is that resuming a killed sweep resumes the *same* sweep. Because the sweep costs enough
that nobody reruns it from scratch, the journal is the thing that will actually be trusted, and
every way of trusting it wrongly — a record from another corpus, an epoch whose parent weights were
cleaned away — produces a table that looks exactly as reasonable as a correct one.

Nothing here loads torch or trains anything; the whole file runs on the dependency-light package.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil

import pytest

from retrieval.index import BASE_EMBED_MODEL, FT_EMBED_MODEL, config_for, query_prefix
from scripts.train_embed import (
    Pair,
    _banked,
    _fingerprint,
    _hms,
    _journal_append,
    _journal_read,
    _next_up,
    _Progress,
    _resume_refusal,
    _sweep_grid,
    audit_batches,
    collision_free_batches,
    load_beir_dir,
    load_pairs,
)

CHUNKING = {"structure_aware": True, "size": 256, "overlap": 0.0}


def _pair(qid: str, positive: str, gold: set[str], negatives=("n1", "n2")) -> Pair:
    return Pair(question_id=qid, family="procedure_lookup", query=f"query for {qid}",
                positive=positive, negatives=list(negatives), gold=frozenset(gold))


# ── the batching rule: the mining pitfall, one layer down ──────────────────────────────────

def test_two_pairs_from_one_question_never_share_a_batch():
    """The sharpest case, and very nearly the only case here: 2,162 of this project's 2,189
    training rows have a same-question sibling (527 of 554 questions have more than one gold
    passage, and the widest has 12). Any two rows from one question share a gold set, so each is
    the other's labelled-irrelevant candidate. At 99% of the training set this is not an edge the
    sampler handles — it is most of what the sampler does."""
    gold = {"p1", "p2", "p3"}
    pairs = [_pair("q1", p, gold) for p in sorted(gold)]
    # Independent company, so the assertion runs against real batches instead of an empty list —
    # three mutually-colliding rows on their own produce three batches of one and get dropped,
    # which would make the loop below vacuously true.
    pairs += [_pair(f"filler{i}", f"f{i}", {f"f{i}"}) for i in range(9)]
    batches, stats = collision_free_batches(pairs, batch_size=4, rng=random.Random(0))

    assert len(batches) >= 3
    assert stats["rows_batched"] == len(pairs)
    for batch in batches:
        assert len({p.question_id for p in batch}) == len(batch)
    assert stats["collisions_deferred"] >= 2


def test_a_positive_is_never_another_rows_in_batch_negative():
    """The general rule, in both directions. Gold sets differ in size, so a candidate can be clean
    against the batch while a batch member is not clean against the candidate — checking one
    direction only would let those through."""
    pairs = [
        _pair("q1", "shared", {"shared", "a"}),
        _pair("q2", "b", {"b", "shared"}),        # its gold contains q1's positive
        _pair("q3", "c", {"c"}),
    ]
    batches, _ = collision_free_batches(pairs, batch_size=8, rng=random.Random(1))
    assert audit_batches(batches) == 0


def test_a_collision_costs_an_ordering_not_an_example():
    """Deferral, not rejection. A row that collides with the batch being filled goes back in the
    queue and lands in a later one — dropping it instead would quietly shrink the training set by
    however many gold passages the corpus happens to restate, which is the number this project is
    about. Four mutually-colliding rows plus enough independent company to pad the batches: all
    four must be trained on, just never together."""
    gold = {"p1", "p2", "p3", "p4"}
    pairs = [_pair("q1", p, gold) for p in sorted(gold)]
    pairs += [_pair(f"filler{i}", f"f{i}", {f"f{i}"}) for i in range(8)]
    batches, stats = collision_free_batches(pairs, batch_size=2, rng=random.Random(2))

    placed = [p.positive for batch in batches for p in batch]
    assert sorted(set(placed) & gold) == sorted(gold)
    assert stats["rows_unplaceable"] == 0
    assert stats["rows_dropped_singleton"] == 0
    assert audit_batches(batches) == 0


def test_rows_that_can_only_be_batched_alone_are_counted_not_quietly_lost():
    """The one path that costs a training example. Four rows from one question and nothing else can
    never form a legal batch of two — each would be alone, and a batch of one has no in-batch
    negatives. Dropping them is right; dropping them silently is not, because the questions this
    happens to are the most-restated ones, which are exactly the questions the fact table is for."""
    gold = {"p1", "p2", "p3", "p4"}
    pairs = [_pair("q1", p, gold) for p in sorted(gold)]
    batches, stats = collision_free_batches(pairs, batch_size=2, rng=random.Random(2))

    assert batches == []
    assert stats["rows_dropped_singleton"] == len(pairs)
    assert stats["rows_batched"] == 0


def test_singleton_batches_are_dropped_rather_than_trained_on():
    """A batch of one has no in-batch negatives, so its gradient comes from a different objective
    than every other step. Training it would make the batch-size column untrue for that step."""
    gold = {"p1", "p2", "p3"}
    pairs = [_pair("q1", p, gold) for p in sorted(gold)]
    batches, stats = collision_free_batches(pairs, batch_size=2, rng=random.Random(3))

    assert all(len(batch) > 1 for batch in batches)
    assert stats["rows_batched"] + stats["rows_dropped_singleton"] == len(pairs)


def test_independent_rows_fill_the_batch_to_the_target():
    """The rule must not be so eager that it starves the batch: rows with disjoint gold sets are
    exactly what a batch is for, and a sampler that split them would silently shrink the effective
    batch size — which in InfoNCE means silently making the task easier."""
    pairs = [_pair(f"q{i}", f"p{i}", {f"p{i}"}) for i in range(16)]
    batches, stats = collision_free_batches(pairs, batch_size=8, rng=random.Random(4))

    assert [len(b) for b in batches] == [8, 8]
    assert stats["collisions_deferred"] == 0


def test_the_audit_is_not_vacuous():
    """`audit_batches` is what the report's verdict is computed from, so it has to be able to fail.
    Hand it the batch the sampler refuses to build and it must find the violation."""
    gold = {"p1", "p2"}
    bad = [[_pair("q1", "p1", gold), _pair("q1", "p2", gold)]]
    assert audit_batches(bad) == 1


# ── the training rows themselves ───────────────────────────────────────────────────────────

def test_pairs_are_one_per_gold_passage_with_the_full_gold_set_attached(tmp_path):
    """Each gold passage is a legitimate positive, and every row carries the whole fact-expanded
    gold set — not just its own positive — because the gold set is what the collision rule reads."""
    path = tmp_path / "negatives.jsonl"
    path.write_text(json.dumps({
        "question_id": "q1", "family": "near_duplicate", "split": "train", "query": "why",
        "positives": ["p1", "p2"], "negatives": ["n1", "n2", "n3"], "negative_ranks": [1, 2, 3],
    }) + "\n", encoding="utf-8")

    pairs = load_pairs(path)
    assert [p.positive for p in pairs] == ["p1", "p2"]
    assert all(p.gold == frozenset({"p1", "p2"}) for p in pairs)
    assert all(p.negatives == ["n1", "n2", "n3"] for p in pairs)


def test_negatives_keep_the_miners_hardest_first_order(tmp_path):
    """The mined order IS the hardness signal the baseline retrieval pass paid for. The trainer
    takes the first K, so re-sorting or shuffling here would spend that pass and discard it."""
    path = tmp_path / "negatives.jsonl"
    path.write_text(json.dumps({
        "question_id": "q1", "family": "causal_recall", "split": "train", "query": "why",
        "positives": ["p1"], "negatives": ["hardest", "middle", "easiest"],
        "negative_ranks": [1, 7, 44],
    }) + "\n", encoding="utf-8")

    assert load_pairs(path)[0].negatives[0] == "hardest"


def test_a_question_with_no_negatives_is_skipped(tmp_path):
    """Contrastive training needs something to contrast. A row with an empty negative list would
    train on in-batch negatives only, which is a different objective from every other row."""
    path = tmp_path / "negatives.jsonl"
    path.write_text("\n".join([
        json.dumps({"question_id": "q1", "family": "synthesis", "split": "train", "query": "a",
                    "positives": ["p1"], "negatives": [], "negative_ranks": []}),
        json.dumps({"question_id": "q2", "family": "synthesis", "split": "train", "query": "b",
                    "positives": ["p2"], "negatives": ["n1"], "negative_ranks": [1]}),
    ]) + "\n", encoding="utf-8")

    assert [p.question_id for p in load_pairs(path)] == ["q2"]


# ── the guards on the *_ft configs ─────────────────────────────────────────────────────────

def test_a_missing_checkpoint_is_an_error_not_a_fallback_to_the_base():
    """The expensive silent failure: falling back to BASE_EMBED_MODEL would emit a `dense_ft` row
    identical to `dense_base` and read as "fine-tuning did nothing" — a wrong conclusion that
    someone might believe."""
    with pytest.raises(FileNotFoundError) as excinfo:
        config_for("dense_ft", CHUNKING, embed_model="checkpoints/was-never-trained")
    assert "train-embed" in str(excinfo.value)


def test_the_base_checkpoint_cannot_be_scored_under_an_ft_name():
    """The same failure, done deliberately instead of by accident."""
    with pytest.raises(ValueError):
        config_for("dense_ft", CHUNKING, embed_model=BASE_EMBED_MODEL)


def test_the_ft_configs_differ_from_their_baselines_only_in_the_checkpoint(tmp_path):
    """Pitfall 15 as a test. `dense_ft` must be `dense_base` with a different checkpoint and
    `hybrid_rrf_ft` must be `hybrid_rrf` with a different checkpoint — same components, same
    fusion constant — or the ablation delta includes a configuration change."""
    checkpoint = tmp_path / "bge-small-en-v1.5-ft"
    checkpoint.mkdir()

    base = config_for("dense_base", CHUNKING)
    ft = config_for("dense_ft", CHUNKING, embed_model=str(checkpoint))
    assert (ft.use_bm25, ft.use_dense, ft.rrf_k) == (base.use_bm25, base.use_dense, base.rrf_k)
    assert ft.embed_model != base.embed_model

    hybrid = config_for("hybrid_rrf", CHUNKING)
    hybrid_ft = config_for("hybrid_rrf_ft", CHUNKING, embed_model=str(checkpoint))
    assert (hybrid_ft.use_bm25, hybrid_ft.use_dense, hybrid_ft.rrf_k) == (
        hybrid.use_bm25, hybrid.use_dense, hybrid.rrf_k)
    assert hybrid_ft.embed_model != hybrid.embed_model


def test_the_promoted_checkpoint_path_keeps_its_query_prefix():
    """`query_prefix` resolves from the checkpoint NAME, so a fine-tune saved to a directory that
    drops the model family would be searched without the instruction prefix it was trained with.
    The mismatch costs real nDCG and lands inside the row that claims to measure fine-tuning."""
    assert query_prefix(FT_EMBED_MODEL) == query_prefix(BASE_EMBED_MODEL) != ""


# ── the out-of-domain set ──────────────────────────────────────────────────────────────────

def test_a_missing_ood_set_is_reported_rather_than_invented():
    """None, not an exception and not a zero. A zero would enter the report as catastrophic
    forgetting; an exception would make the forgetting check able to fail the training run."""
    assert load_beir_dir(pytest.importorskip("pathlib").Path("data/ood/definitely-not-here")) is None


def test_beir_loader_keeps_judged_queries_and_skips_the_header(tmp_path):
    """Unjudged queries score 0 by construction, so averaging them in would report the fraction of
    the query file that happens to be in this split as a retrieval result."""
    (tmp_path / "corpus.jsonl").write_text("\n".join([
        json.dumps({"_id": "d1", "title": "T", "text": "body one"}),
        json.dumps({"_id": "d2", "title": "", "text": "body two"}),
    ]), encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text("\n".join([
        json.dumps({"_id": "q1", "text": "judged"}),
        json.dumps({"_id": "q2", "text": "not judged"}),
    ]), encoding="utf-8")
    (tmp_path / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8")

    ood = load_beir_dir(tmp_path)
    assert set(ood["queries"]) == {"q1"}
    assert ood["qrels"]["q1"] == {"d1": 1}
    assert ood["passages"]["d1"].startswith("T ")


def test_capping_the_ood_corpus_never_drops_a_judged_passage(tmp_path):
    """The cap is there to keep the check quick. Dropping a judged passage to honour it would make
    the metric unwinnable for that query and read as forgetting."""
    rows = [json.dumps({"_id": f"d{i}", "title": "", "text": f"body {i}"}) for i in range(10)]
    (tmp_path / "corpus.jsonl").write_text("\n".join(rows), encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "judged"}), encoding="utf-8")
    (tmp_path / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td9\t1\n", encoding="utf-8")

    ood = load_beir_dir(tmp_path, max_passages=3)
    assert len(ood["passages"]) == 3
    assert "d9" in ood["passages"]


# --------------------------------------------------------------------------------------
# The journal — a resume must be the same experiment, or it is a blended table
# --------------------------------------------------------------------------------------
# The sweep is nine fine-tune passes and nine corpus re-embeds, so a run that dies partway used to
# throw all of it away. Resume fixes the cost; these tests defend the thing resume can break, which
# is the table's meaning. Every way of wrongly reusing a record produces plausible rows — a number
# from a different corpus, or an epoch trained from weights that are no longer on disk — so the
# refusals are pinned here rather than left to the fingerprint looking careful.

FP_ARGS = {"corpus_hash": "c" * 64, "chunking_hash": "k" * 64, "seed": 1, "epochs": 3,
           "hard_negatives": 4, "lr": 2e-5, "pairs": 2189, "batch_sizes": (16, 32, 64),
           "mining_corpus_hash": "m" * 64}


def _journal(path, fingerprint, *entries):
    """Write (batch_size, epoch) rows, creating each one's checkpoint directory."""
    lines = []
    for batch_size, epoch in entries:
        checkpoint = path.parent / f"bge-small-en-v1.5-ft-b{batch_size}-e{epoch}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        lines.append(json.dumps({"fingerprint": fingerprint, "record": {
            "batch_size": batch_size, "epoch": epoch, "checkpoint": str(checkpoint),
            "dev_ndcg@10": 0.5, "dev_delta": 0.01}}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_finished_leg_is_returned_in_epoch_order(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2), (16, 3))
    done = _journal_read(path, "fp")
    assert [r["epoch"] for r in done[16]] == [1, 2, 3]


def test_a_record_from_another_experiment_is_not_resumed_into(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "some-other-run", (16, 1), (16, 2))
    assert _journal_read(path, "fp") == {}


def test_a_gap_truncates_the_prefix_because_epoch_n_trains_from_epoch_n_minus_one(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 3))
    # Epoch 3's weights descend from an epoch 2 that was never recorded, so 3 is not resumable and
    # claiming it would report a checkpoint the run cannot reproduce.
    assert [r["epoch"] for r in _journal_read(path, "fp")[16]] == [1]


def test_a_cleaned_checkpoint_truncates_the_prefix(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2), (16, 3))
    shutil.rmtree(tmp_path / "bge-small-en-v1.5-ft-b16-e2")
    # `make clean` between runs is the ordinary way this happens: the journal still claims three
    # epochs and only one of them has weights to continue from.
    assert [r["epoch"] for r in _journal_read(path, "fp")[16]] == [1]


def test_legs_are_tracked_independently(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2), (16, 3), (32, 1))
    done = _journal_read(path, "fp")
    assert [r["epoch"] for r in done[16]] == [1, 2, 3]
    assert [r["epoch"] for r in done[32]] == [1]


def test_an_absent_journal_is_a_cold_start_not_an_error(tmp_path):
    assert _journal_read(tmp_path / "nothing.jsonl", "fp") == {}


def test_append_then_read_round_trips(tmp_path):
    path = tmp_path / "journal.jsonl"
    checkpoint = tmp_path / "ck"
    checkpoint.mkdir()
    _journal_append(path, "fp", {"batch_size": 16, "epoch": 1, "checkpoint": str(checkpoint)})
    _journal_append(path, "fp", {"batch_size": 16, "epoch": 2, "checkpoint": str(checkpoint)})
    assert len(_journal_read(path, "fp")[16]) == 2


def test_the_same_experiment_fingerprints_the_same():
    assert _fingerprint(**FP_ARGS) == _fingerprint(**FP_ARGS)


@pytest.mark.parametrize("field,value", [
    ("corpus_hash", "d" * 64),        # different corpus: the dev numbers are not comparable
    ("chunking_hash", "j" * 64),      # different passages under the same corpus
    ("mining_corpus_hash", "n" * 64), # negatives mined from something else
    ("seed", 2),                      # different split, so a different dev set
    ("epochs", 2),                    # moves the LR schedule's denominator, so every step differs
    ("hard_negatives", 8),            # different loss input per anchor
    ("lr", 3e-5),
    ("pairs", 1000),                  # --limit, or a re-mine
    ("batch_sizes", (16, 32)),        # the sweep's own shape is part of the deliverable
])
def test_every_input_the_numbers_depend_on_changes_the_fingerprint(field, value):
    assert _fingerprint(**{**FP_ARGS, field: value}) != _fingerprint(**FP_ARGS)


def test_the_fingerprint_tracks_this_files_source():
    """An edited loss or batching rule must start a new table, not append to the old one.

    The check is indirect on purpose: the fingerprint is a hash, so the only observable property is
    that it moves. Recomputing the payload here without the source key and asserting the two differ
    is what pins the key as *present* — a fingerprint blind to the code is the one failure mode the
    argument-sensitivity tests above cannot see.
    """
    payload = {
        "corpus_hash": FP_ARGS["corpus_hash"], "chunking_hash": FP_ARGS["chunking_hash"],
        "mining_corpus_hash": FP_ARGS["mining_corpus_hash"], "seed": FP_ARGS["seed"],
        "epochs": FP_ARGS["epochs"], "hard_negatives": FP_ARGS["hard_negatives"],
        "lr": FP_ARGS["lr"], "pairs": FP_ARGS["pairs"],
        "batch_sizes": list(FP_ARGS["batch_sizes"]),
    }
    without_source = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    assert _fingerprint(**FP_ARGS) != without_source


def test_a_leg_with_a_matching_state_file_resumes(tmp_path):
    assert _resume_refusal(state_path=tmp_path / "s.pt", state_exists=True,
                           saved_epoch=1, epochs_done=1) is None


def test_a_missing_state_file_retrains_the_leg(tmp_path):
    assert "missing" in _resume_refusal(state_path=tmp_path / "s.pt", state_exists=False,
                                       saved_epoch=None, epochs_done=1)


def test_a_state_file_one_epoch_ahead_of_the_journal_is_refused(tmp_path):
    """The window between the two writes, which is the only one a kill can land in.

    The state file is overwritten per epoch and the journal only appends, so a run killed between
    `torch.save` and the journal line leaves the state describing epoch N while the journal resumes
    at N. Pairing epoch N-1's weights with epoch N's optimizer moments trains a model nobody asked
    for and reports it in the same table as the runs that were not interrupted.
    """
    reason = _resume_refusal(state_path=tmp_path / "s.pt", state_exists=True,
                             saved_epoch=2, epochs_done=1)
    assert "describes epoch 2" in reason and "resumes at epoch 2" in reason


def test_a_state_file_behind_the_journal_is_refused_too(tmp_path):
    assert _resume_refusal(state_path=tmp_path / "s.pt", state_exists=True,
                           saved_epoch=1, epochs_done=2) is not None


# --------------------------------------------------------------------------------------
# --stop-after — the progress a stopped run reports is the progress the next run inherits
# --------------------------------------------------------------------------------------
# One epoch per invocation is only cheaper than one long run if the count it prints is the count
# the next run resumes from. These pin the two ways it could drift: counting the journal file
# instead of the loop, and never counting an epoch the journal cannot actually continue.


def test_banked_counts_the_sweeps_epochs_not_the_journals_lines(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2), (16, 3), (32, 1))
    assert _banked(path, "fp", (16, 32, 64), 3) == (4, 9)


def test_banked_ignores_a_leg_that_is_not_in_this_sweep(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (128, 1))
    # A batch size dropped from --batch-sizes still has journal rows; counting them would report
    # progress towards a sweep this run is not doing.
    assert _banked(path, "fp", (16, 32), 3) == (1, 6)


def test_banked_does_not_count_an_epoch_whose_checkpoint_is_gone(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2))
    shutil.rmtree(tmp_path / "bge-small-en-v1.5-ft-b16-e2")
    # `_journal_read` truncates the prefix, so the next run retrains epoch 2. Reporting 2 banked
    # would tell the user the sweep is one epoch further along than the run after it will find.
    assert _banked(path, "fp", (16,), 3) == (1, 3)


def test_banked_caps_a_leg_at_this_runs_epoch_count(tmp_path):
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2), (16, 3))
    assert _banked(path, "fp", (16,), 2) == (2, 2)


def test_a_cold_start_has_banked_nothing(tmp_path):
    assert _banked(tmp_path / "nothing.jsonl", "fp", (16, 32, 64), 3) == (0, 9)
    assert _banked(None, "fp", (16, 32, 64), 3) == (0, 9)


# ── knowing where the sweep is ─────────────────────────────────────────────────────────────
#
# The status grid is the thing an operator reads before deciding to spend an evening on another
# leg, so the failure that matters is not a misaligned column — it is a grid that claims progress
# the trainer will not actually resume from. It is therefore built from `_journal_read`'s
# truncated prefixes rather than from the journal's raw lines, and these pin that.


def _done(*epochs_by_batch):
    return {b: [{"epoch": e, "dev_ndcg@10": 0.4 + e / 100} for e in range(1, n + 1)]
            for b, n in epochs_by_batch}


def test_the_grid_marks_finished_epochs_and_leaves_the_rest_empty():
    grid = _sweep_grid(_done((16, 2)), (16, 32), 3)
    assert "batch  16  [x][x][ ]" in grid
    assert "batch  32  [ ][ ][ ]" in grid


def test_the_grid_shows_the_dev_score_of_every_epoch_it_claims():
    grid = _sweep_grid(_done((16, 2)), (16,), 3)
    assert "e1 0.4100" in grid and "e2 0.4200" in grid


def test_the_grid_never_claims_more_epochs_than_this_sweep_runs():
    # A journal from a 3-epoch sweep read back under --epochs 2 describes a different experiment;
    # the fingerprint refuses it, and until it does the grid must not draw a third cell.
    grid = _sweep_grid(_done((16, 3)), (16,), 2)
    assert "batch  16  [x][x]" in grid
    assert "[x][x][x]" not in grid


def test_next_up_is_the_first_unfinished_epoch_in_the_order_the_sweep_walks():
    assert _next_up(_done((16, 3), (32, 1)), (16, 32, 64), 3) == "batch 32 epoch 2"


def test_next_up_on_a_cold_start_is_the_first_leg():
    assert _next_up({}, (16, 32, 64), 3) == "batch 16 epoch 1"


def test_a_complete_sweep_has_nothing_next_up():
    assert _next_up(_done((16, 3), (32, 3), (64, 3)), (16, 32, 64), 3) is None
    assert "sweep is complete" in _sweep_grid(_done((16, 3)), (16,), 3)


def test_the_grid_does_not_count_an_epoch_whose_checkpoint_is_gone(tmp_path):
    # End to end through the reader, because that truncation is the whole reason the grid is not
    # built from the journal's own lines.
    path = tmp_path / "journal.jsonl"
    _journal(path, "fp", (16, 1), (16, 2))
    shutil.rmtree(tmp_path / "bge-small-en-v1.5-ft-b16-e1")
    assert "batch  16  [ ][ ][ ]" in _sweep_grid(_journal_read(path, "fp"), (16,), 3)


# ── the live step counter ──────────────────────────────────────────────────────────────────


def test_the_counter_draws_step_one_and_then_stays_quiet(capsys):
    # Two claims in one. A line per step at ~1.5s/step would be several hundred lines per epoch in
    # a log file, which is the same unreadable as no output at all — so 20 steps inside one
    # interval are 20 updates and one line. But that line is drawn on step 1 rather than withheld
    # until the interval elapses, because "one step finished" is the fact worth having early.
    bar = _Progress("b16 e1", 100, tty=False, line_every=1000.0)
    for step in range(1, 21):
        bar.update(step, 0.5)
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "step    1/100" in out


def test_the_counter_reports_the_step_the_percentage_and_an_eta(capsys):
    bar = _Progress("b16 e1", 100, tty=False, line_every=0.0)
    bar.update(25, 0.4242)
    out = capsys.readouterr().out
    assert "step   25/100" in out and "25%" in out and "loss 0.4242" in out and "eta" in out


def test_the_final_draw_lands_on_its_own_line_whatever_the_redraw_interval(capsys):
    bar = _Progress("b16 e1", 10, tty=True, redraw_every=1000.0)
    bar.update(10, 0.3)
    bar.draw()
    assert capsys.readouterr().out.endswith("\n")


def test_a_counter_that_has_not_stepped_yet_does_not_divide_by_zero(capsys):
    _Progress("b16 e1", 10, tty=False).draw()
    assert "step    0/10" in capsys.readouterr().out


def test_durations_read_as_durations():
    assert _hms(9) == "9s"
    assert _hms(75) == "1m15s"
    assert _hms(3700) == "1h01m"
    # A negative ETA is what a finished counter computes; it is not an error, it is zero.
    assert _hms(-5) == "0s"
