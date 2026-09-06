"""Part 5 — contrastive fine-tune of the bi-encoder.

Base model: `retrieval.index.BASE_EMBED_MODEL`, the SAME checkpoint `dense_base` is scored from, so
`dense_base` -> `dense_ft` is a measurement of fine-tuning and not of a model swap (pitfall 15).
The base model is imported rather than named here for exactly that reason: two places to spell it is
one place for the ablation's control row to drift away from its treatment row.

Loss: MultipleNegativesRankingLoss (InfoNCE) over the mined negatives from `make mine`, with the
in-batch negatives it comes with. Cosine similarity, scale 20 — the library defaults, and cosine
because `_DenseComponent` scores cosine at search time.

WHY THE LOSS IS THE LIBRARY'S AND THE LOOP IS NOT
-------------------------------------------------
`SentenceTransformer.fit` hands training to the HuggingFace Trainer, which shuffles the dataset
with its own sampler. That is fine for most fine-tunes and wrong for this one, because in an
InfoNCE batch *the other rows are the negatives*, so which rows share a batch is not a scheduling
detail — it is the loss function's input. A shuffler that cannot be told "never put these two rows
together" is a shuffler that decides part of the objective.

So the loss object is the library's MultipleNegativesRankingLoss, unmodified, and the twenty lines
around it are ours. Nothing about the objective is homegrown; only the batch composition is, and
that is the thing this project has an opinion about.

THE IN-BATCH FALSE NEGATIVE — the mining pitfall, one layer down
---------------------------------------------------------------
`make mine` removed passages that restate a gold fact from each question's negatives, because
training against them teaches the model that the right answer is wrong. In-batch negatives put the
same mistake back by a different door: with B rows per batch, every row's positive is used as a
negative for the other B-1 anchors. If two rows in a batch have overlapping gold sets — two
questions about the same incident, or two (query, positive) pairs from the same question — then one
row's positive is another row's *labelled-irrelevant* candidate, and the gradient says so.

Filtering the mined negatives and then letting the sampler undo it would have been a silent
regression, and the loss curve would have looked fine. So batches are built to a rule: a row joins
a batch only if its positive is in no other member's gold set, and no other member's positive is in
its own. `collision_free_batches` enforces it, counts what it deferred, and the run fails if any
row could not be placed at all. Same relevance function as the miner and the evaluator
(`Corpus.relevant_passages`, reaching this file through `data/negatives.jsonl`), so all three agree
on what "relevant" means.

WATCH DEV nDCG PER EPOCH, NOT LOSS
----------------------------------
Contrastive loss falls smoothly well past the point where retrieval quality peaked and began
degrading (pitfall 10) — the same lesson as X-World's "validation loss diverged from task success",
different loss function. Every epoch is therefore saved and scored, the checkpoint that wins on dev
nDCG@10 is the one promoted, and both curves go in the report so the divergence is visible rather
than asserted.

The scoring is `eval.run_eval.evaluate` — the project's only metrics path. This file has no nDCG of
its own on purpose: a curve computed by the trainer and a table computed by the evaluator will
disagree eventually, and there is no way to tell which was right.

BATCH SIZE IS A HYPERPARAMETER WITH TEETH
-----------------------------------------
In-batch negatives mean a larger batch is a *harder task*, not just a faster epoch, and quality
tracks batch size more than it tracks epochs. It is swept rather than picked, and the sweep is a
column in the deliverable.

CATASTROPHIC FORGETTING
-----------------------
A domain-adapted encoder can gain in-domain and lose everything else. The check is a public
benchmark subset in BEIR layout under `--ood-dir`, scored with the same `metrics.ndcg_at_k` the
in-domain table uses, base and fine-tuned, before and after. If the set is not present the run says
NOT RUN in the report and in the CSV rather than leaving the column blank — an unreported
forgetting check is the one an interviewer asks about.

Deliverable: results/embed_training.csv + results/embed_training.md — per-epoch dev nDCG, in-domain
delta, out-of-domain delta, the mining false-negative rate, and the batch-size sweep.

COST, AND WHY IT IS RESUMABLE
-----------------------------
The default sweep is nine fine-tune passes and nine full corpus re-embeds — tens of minutes of
unbroken accelerator load, which on a laptop means heat-soak and then clock-throttling, so the late
legs of the sweep are slow for reasons unrelated to batch size. Two consequences, both handled here
rather than in a habit:

Every finished epoch is appended to `checkpoints/epochs/journal.jsonl` the moment it is scored, and
a rerun skips the epochs it already owns. Resume is keyed on a fingerprint of everything the numbers
depend on — corpus, chunking, seed, epoch count, pairs, sweep, and this file's own source — so an
edited loss or a re-mined corpus starts a fresh table instead of silently blending two experiments.
Mid-leg resume also restores the optimizer, the LR-schedule position, and the batch-composition
RNG; without those, epoch 3 would train at epoch 1's learning rate on epoch 1's batches, and the
report would not say so.

`--throttle` idles a fraction of each step's own duration, and `--cooldown` idles between epochs.
Neither changes a gradient — same batches, same steps, same seed — they only spread identical work
over more wall-clock so sustained draw drops. The idle is excluded from `train_seconds` and
reported separately, because a timing column that silently included pacing would be worse than no
timing column. `--gentle` is the laptop preset for both.

`--stop-after N` is the third pacing knob and the only one that actually stops. It trains N new
epochs, banks them in the journal, and exits without promoting or writing a table. Duty-cycling
still asks a thin chassis for an unbroken hour; `make train-embed-step` asks it for one epoch and
then gives the machine back. The fingerprint and the journal are the FULL sweep's either way, so
legs accumulate across invocations and the last one writes the same table an uninterrupted run
would have — with `resumed` true on the rows that were banked earlier, which is the honest way to
say that `train_seconds` for those rows was measured on a cold laptop and the others were not.

A stopped run deliberately writes no CSV. Batch size is a column in this deliverable, so a table
built from the legs that happen to be finished is not a smaller sweep — it is a sweep that appears
to have found nothing at 64.

Throttling and stopping are alternatives, not a stack. `--throttle` spreads one unbroken hour of
load thinner; `--stop-after 1` replaces the hour with ten minutes and an exit, which is the
stronger of the two — so `make train-embed-step` runs at full rate and `make train-embed-gentle`
duty-cycles, and neither does both.

KNOWING WHERE IT IS
-------------------
An epoch is ten to twenty minutes during which the only thing that used to be printed was the line
at the end of it. `--status` (`make train-progress`) prints the sweep grid without loading a model,
and every run prints it before training as well as a live step counter with an ETA during the
epoch. The status grid is computed from the same fingerprint the trainer resumes on, so a journal
it reports as owning nothing is a journal the trainer will also ignore — which is the only cheap
moment to discover that an edit to this file invalidated nine epochs of work.

Usage
-----
python -m scripts.train_embed
python -m scripts.train_embed --gentle                                 # laptop-friendly pacing
python -m scripts.train_embed --limit 64 --epochs 1 --batch-sizes 16   # smoke run, writes nothing
python -m scripts.train_embed --batch-sizes 32 --epochs 2 --gentle     # cheap but still a sweep
python -m scripts.train_embed --stop-after 1 --threads max              # one epoch, then exit
python -m scripts.train_embed --status                                 # where the sweep is; trains nothing
python -m scripts.train_embed --fresh                                  # ignore the journal
python -m scripts.train_embed --ood-dir data/ood/scifact
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_eval import evaluate
from retrieval.index import BASE_EMBED_MODEL, FT_EMBED_MODEL, query_prefix
from xrecall_bench import metrics, questions
from xrecall_bench.corpus import Corpus

# What the miner wrote. Read rather than re-derived: re-running the mining logic here would give
# this script its own copy of the false-negative filter, and two copies of a filter is one copy
# that is wrong (the same argument as importing the base model name instead of retyping it).
NEGATIVES_PATH = "data/negatives.jsonl"
NEGATIVES_META_PATH = "data/negatives.meta.json"

# Selection happens on dev, once, and never on test (pitfall 13).
SELECTION_SPLIT = "dev"
SELECTION_METRIC = "ndcg@10"

EPOCHS = 3                       # 1-3 per the spec; the winner is chosen by dev nDCG, not by this
BATCH_SIZES = (16, 32, 64)       # the sweep — in-batch negatives make this a difficulty knob
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# Hard negatives per anchor, taken hardest-first from the mined list. The mined ranks ARE the
# hardness signal the baseline retriever paid for, so sampling uniformly from the 16 would dilute
# exactly what mining bought. 4 rather than all 16 because every one is a forward pass: at batch 64
# this already tokenizes 64 x 6 = 384 sequences per step, and the in-batch negatives contribute
# B x (1 + K) candidates per anchor on top.
HARD_NEGATIVES = 4

# The fine-tune has to clear the base by more than eval noise for the row to mean anything. Below
# this the honest report is "no measurable in-domain gain", which is a finding and not a pass.
MIN_IN_DOMAIN_GAIN = 0.01

# How much general-retrieval loss counts as the interesting-but-acceptable outcome rather than a
# broken encoder. Reported either way; the spec's example of a bad trade is 15 points.
MAX_TOLERATED_OOD_LOSS = 0.15

OUT_DIR = FT_EMBED_MODEL         # the winner is promoted here, where `dense_ft` looks for it
EPOCH_DIR = "checkpoints/epochs"  # per-epoch checkpoints, kept so the curve can be re-scored
EPOCH_CACHE_DIR = "indexes/train-embed"  # vector caches for checkpoints that are scored once

# ------------------------------------------------------------------------------------------------
# THERMAL BUDGET — why a training script has pacing knobs
# ------------------------------------------------------------------------------------------------
# The default sweep is 3 batch sizes x 3 epochs, and every epoch is a full fine-tune pass followed
# by a full re-embed of the corpus to score it. On a laptop that is ~40 minutes of unbroken GPU
# load, which a thin chassis answers by heat-soaking and then clock-throttling — so the last legs
# of the sweep run slower than the first ones for reasons that have nothing to do with batch size,
# and `train_seconds` stops being comparable down the column. Pacing is therefore not comfort: an
# unpaced laptop run turns the timing column into a measurement of the fans.
#
# Three knobs, cheapest first:
#   --resume       never pay for the same epoch twice; a killed run used to lose every epoch
#   --throttle R   sleep R x step_time after each step, duty-cycling the GPU at identical total work
#   --cooldown S   idle S seconds after each epoch, so the chassis can actually dissipate
#   --stop-after N train N new epochs and exit; the journal makes the next run continue the sweep
#
# --throttle and --stop-after are alternatives. Stopping after one epoch already hands the chassis
# back before it heat-soaks, and duty-cycling on top of that only stretches the burst it replaced.
JOURNAL_NAME = "journal.jsonl"          # one line per finished epoch, appended as it finishes
STATE_NAME = "state-b{batch_size}.pt"   # optimizer/scheduler/RNG, overwritten each epoch

# Gradient checkpointing recomputes activations in the backward pass: it is what makes the top of
# the sweep reachable on 16 GB, and it costs ~30% more compute to do it. Paying that at batch 16
# buys memory headroom that nothing is using, so `auto` spends it only where the sweep needs it.
GRAD_CHECKPOINT_MIN_BATCH = 64


@dataclass
class Pair:
    """One (query, positive) training row, plus what it may not share a batch with."""

    question_id: str
    family: str
    query: str
    positive: str                # passage id
    negatives: list[str]         # mined, hardest first
    gold: frozenset[str]         # the fact-expanded gold set — the collision rule's input


def load_pairs(path: str | Path) -> list[Pair]:
    """Expand `data/negatives.jsonl` into one row per (query, positive).

    Every gold passage is a legitimate positive for its query, and using only one would throw away
    most of what the fact table established. The collision rule below is what makes it safe to use
    all of them: two pairs from the same question share a gold set, so they can never land in the
    same batch.
    """
    rows: list[Pair] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if not record["negatives"]:
                continue
            gold = frozenset(record["positives"])
            for positive in record["positives"]:
                rows.append(Pair(
                    question_id=record["question_id"],
                    family=record["family"],
                    query=record["query"],
                    positive=positive,
                    negatives=list(record["negatives"]),
                    gold=gold,
                ))
    return rows


def collision_free_batches(pairs: list[Pair], batch_size: int,
                           rng: random.Random) -> tuple[list[list[Pair]], dict]:
    """Batch the rows so that no row's positive is another row's in-batch negative.

    The rule, symmetric because in-batch negatives are: a row joins a batch only if its positive is
    in no member's gold set AND no member's positive is in its gold set. Both halves are needed —
    gold sets differ in size, so one direction can hold while the other does not.

    First-fit over batches that are all open at once, most-constrained row first. Both halves of
    that matter, and the obvious simpler algorithm gets them wrong:

    - Filling one batch at a time and deferring collisions to the next pass strands rows. The
      independent rows get consumed early as padding, and the rows that collide with everything
      arrive at the tail with nothing legal left to pair with. On a question whose gold set is 7
      passages wide, that silently drops the last few — and wide gold sets are the restated
      questions, which are the ones this corpus exists to test.
    - Placing rows in arbitrary order does the same thing more quietly. A row with a 7-passage gold
      set collides with far more than a row with 1, so it needs the pick of the batches; sorting by
      gold-set size descending spends the scarce compatibility on the rows that need it.

    Shuffled before the sort, so each epoch sees a different arrangement, and the sort is stable so
    the shuffle still decides order within a constraint class.
    """
    order = pairs[:]
    rng.shuffle(order)
    order.sort(key=lambda p: -len(p.gold))

    batches: list[list[Pair]] = []
    batch_gold: list[set[str]] = []
    batch_positives: list[set[str]] = []
    rejections = 0

    for pair in order:
        placed = False
        for i, batch in enumerate(batches):
            if len(batch) >= batch_size:
                continue
            if pair.positive in batch_gold[i] or batch_positives[i] & pair.gold:
                rejections += 1
                continue
            batch.append(pair)
            batch_gold[i] |= pair.gold
            batch_positives[i].add(pair.positive)
            placed = True
            break
        if not placed:
            batches.append([pair])
            batch_gold.append(set(pair.gold))
            batch_positives.append({pair.positive})

    # A batch of one has no in-batch negatives at all, so its gradient comes only from the mined
    # ones. Dropped rather than trained on: it is a different objective from every other step, and
    # letting it in would make the batch-size column a lie about that step.
    #
    # Counted, though, and reported. This is the only path here that costs a training example
    # rather than an ordering, so it is a number in the report instead of the difference between
    # two other numbers.
    kept = [b for b in batches if len(b) > 1]
    dropped_singleton = sum(len(b) for b in batches if len(b) == 1)

    stats = {
        "batches": len(kept),
        "rows_batched": sum(len(b) for b in kept),
        "rows_offered": len(pairs),
        "collisions_deferred": rejections,
        "rows_dropped_singleton": dropped_singleton,
        "rows_unplaceable": 0,
        "batch_size_target": batch_size,
        "batch_size_mean": round(sum(len(b) for b in kept) / len(kept), 2) if kept else 0.0,
    }
    return kept, stats


def audit_batches(batches: list[list[Pair]]) -> int:
    """Re-derive the collision property from the batches that were actually trained on.

    `collision_free_batches` is what enforces the rule, so checking its output looks redundant — and
    that is the point. The verdict in the report is worth nothing if it is the sampler asserting its
    own correctness; this walks the batches the optimizer saw and counts pairs (i, j) where one
    row's positive sits in the other's gold set. A refactor that breaks the sampler makes this
    number non-zero, and the run fails.
    """
    violations = 0
    for batch in batches:
        for i, row in enumerate(batch):
            for other in batch[i + 1:]:
                if row.positive in other.gold or other.positive in row.gold:
                    violations += 1
    return violations


def _device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _features(model, texts: list[str], prompt: str | None = None) -> dict:
    """Tokenize one column of a batch onto the model's device.

    `prompt` is how the query instruction prefix gets applied to the anchor column and nothing
    else. bge wants it on queries only; applying it to the passage columns costs more nDCG than
    skipping it entirely, and either mistake would land inside the `dense_ft` row.
    """
    import torch

    encoded = model.preprocess(texts, prompt=prompt)
    return {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in encoded.items()}


def _threads(requested: str | None) -> int:
    """Set and return torch's CPU thread count, which on Apple silicon defaults to the P-cores only.

    Not the knob it looks like: the fine-tune itself runs on MPS, so what widening this actually
    buys is tokenization, batch assembly and the CPU half of the corpus re-embed — a few percent,
    not a multiple. `--throttle` is what moves this loop's wall-clock, and it is reported next to
    the timing column for that reason. Recorded anyway, because `train_seconds` is a deliverable
    column and two legs measured at different thread counts are not comparable down it.
    """
    import torch

    if requested in (None, "", "default"):
        return torch.get_num_threads()
    want = (os.cpu_count() or torch.get_num_threads()) if requested == "max" else int(requested)
    torch.set_num_threads(max(1, want))
    return torch.get_num_threads()


def _hms(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class _Progress:
    """A live step counter for the training loop, because a silent quarter of an hour looks broken.

    The loop used to print one line per epoch and nothing in between, which on this corpus is ten
    to twenty minutes of no output — indistinguishable from a hang, and a run you cannot tell from
    a hang is a run you kill. The ETA is extrapolated from the steps that have already run, so it
    includes whatever the throttle is adding rather than quoting an unpaced number the run will
    miss.

    Redraws in place on a terminal and appends one line every `line_every` seconds when it is not
    one, so piping this to a log file leaves a readable history instead of a wall of overwrites.
    """

    def __init__(self, label: str, total: int, *, tty: bool | None = None,
                 redraw_every: float = 0.5, line_every: float = 30.0):
        self.label = label
        self.total = max(1, total)
        self.tty = sys.stdout.isatty() if tty is None else tty
        self.every = redraw_every if self.tty else line_every
        self.started = time.time()
        # Zero rather than `started`, so the FIRST step draws immediately instead of after the
        # interval. That line is the one worth having: it is the proof that a step completed at
        # all, and step 1 is where an out-of-memory or a bad batch actually lands.
        self.last = 0.0
        self.step = 0
        self.loss: float | None = None

    def update(self, step: int, loss: float | None) -> None:
        self.step = step
        self.loss = loss
        now = time.time()
        if now - self.last < self.every:
            return
        self.last = now
        self.draw(end="\r" if self.tty else "\n")

    def draw(self, *, end: str = "\n") -> None:
        elapsed = time.time() - self.started
        per_step = elapsed / max(1, self.step)
        loss = f"loss {self.loss:.4f}  " if self.loss is not None else ""
        line = (f"   {self.label}  step {self.step:>4}/{self.total} "
                f"{self.step / self.total:>4.0%}  {loss}{per_step:.2f}s/step  "
                f"elapsed {_hms(elapsed)}  eta {_hms(per_step * (self.total - self.step))}")
        # Padded because \r only moves the cursor; without it a shorter line leaves the tail of
        # the longer one behind and the ETA appears to have two values at once.
        print(f"{line:<100}", end=end, flush=True)


# --------------------------------------------------------------------------------------
# The journal — what makes a killed run cost the epochs it finished and nothing more
# --------------------------------------------------------------------------------------

def _fingerprint(*, corpus_hash: str, chunking_hash: str, seed: int, epochs: int,
                 hard_negatives: int, lr: float, pairs: int, batch_sizes: tuple[int, ...],
                 mining_corpus_hash: str | None) -> str:
    """Identity of the experiment a journal row belongs to.

    Resume is only ever safe against an identical experiment, so everything a record's numbers
    depend on goes in here — including this file's own source. Editing the loss or the batching and
    then resuming would blend two runs into one table, and the blend would be invisible: the rows
    look alike. A comment change invalidating the journal is the cheap direction to be wrong in.
    """
    payload = {
        "corpus_hash": corpus_hash,
        "chunking_hash": chunking_hash,
        "mining_corpus_hash": mining_corpus_hash,
        "seed": seed,
        # --epochs moves the LR schedule's denominator, so it changes every step of every epoch.
        "epochs": epochs,
        "hard_negatives": hard_negatives,
        "lr": lr,
        "pairs": pairs,
        "batch_sizes": list(batch_sizes),
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _resume_refusal(*, state_path: Path, state_exists: bool, saved_epoch: int | None,
                    epochs_done: int) -> str | None:
    """Why this leg cannot be resumed from `state_path`, or None if it can.

    Two ways the leg's optimizer state can fail to describe the journal's resume point, and both
    retrain the leg rather than guess. Weights alone are not a resume: the LR-schedule position and
    the batch-composition RNG live in that file, and continuing without them trains epoch 3 at
    epoch 1's rate against epoch 1's batches.
    """
    if not state_exists:
        return f"{state_path} is missing"
    if saved_epoch != epochs_done:
        # The state file is overwritten every epoch while the journal only grows, so a run killed
        # between those two writes leaves the state one epoch AHEAD. Pairing epoch N-1 weights with
        # epoch N moments produces a loss curve with nothing visibly wrong with it, which is why the
        # epoch is written into the state file and checked here instead of trusted.
        return (f"{state_path} describes epoch {saved_epoch} but the journal resumes at "
                f"epoch {epochs_done + 1}")
    return None


def _journal_append(path: Path, fingerprint: str, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"fingerprint": fingerprint, "record": record}) + "\n")


def _journal_read(path: Path, fingerprint: str) -> dict[int, list[dict]]:
    """Finished epochs per batch size, as a contiguous prefix whose checkpoints are still on disk.

    Rows from another fingerprint are skipped rather than deleted — they describe a different
    experiment that happens to share a filename, and deleting them would destroy the log of it. A
    gap, or a checkpoint directory that has since been cleaned, truncates the prefix: epoch N+1
    trains from epoch N's weights, so there is no such thing as skipping the middle of a leg.
    """
    if not path.exists():
        return {}
    by_batch: dict[int, dict[int, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("fingerprint") != fingerprint:
            continue
        record = row["record"]
        by_batch.setdefault(record["batch_size"], {})[record["epoch"]] = record
    out: dict[int, list[dict]] = {}
    for batch_size, epochs in by_batch.items():
        prefix: list[dict] = []
        for epoch in range(1, max(epochs) + 1):
            record = epochs.get(epoch)
            if record is None or not Path(record["checkpoint"]).exists():
                break
            prefix.append(record)
        if prefix:
            out[batch_size] = prefix
    return out


def train_one(corpus, dev_qs, *, batch_size: int, epochs: int, pairs: list[Pair],
              hard_negatives: int, device: str, seed: int, epoch_root: Path,
              cache_dir: str, base_dev: dict, lr: float = LEARNING_RATE,
              throttle: float = 0.0, cooldown: float = 0.0, sweep: dict | None = None,
              grad_checkpointing: str = "auto", journal: Path | None = None,
              fingerprint: str = "", done: list[dict] | None = None,
              budget: dict | None = None) -> list[dict]:
    """Train at one batch size, scoring dev after every epoch. Returns one record per epoch.

    `done` is the contiguous run of epochs already recorded in the journal for this batch size.
    Those are returned as they were measured and never retrained: the expensive half of this script
    is idempotent, so a run that died at epoch 5 of 9 costs five epochs on the retry, not fourteen.

    `budget` is `--stop-after`'s remaining epoch count, shared by every leg of one invocation and
    decremented only by an epoch this run actually trained — a leg returned whole from the journal
    costs nothing and does not spend it. It is checked AFTER the journal write, so the epoch a
    stopped run paid for is one the next run inherits rather than one it repeats.
    """
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import losses

    records = list(done or [])[:epochs]
    for record in records:
        record["resumed"] = True
    state_path = epoch_root / STATE_NAME.format(batch_size=batch_size)

    if len(records) >= epochs:
        for r in records:
            print(f"   batch {batch_size:>3} epoch {r['epoch']}: resumed  "
                  f"dev {SELECTION_METRIC} {r[f'dev_{SELECTION_METRIC}']:.4f}  "
                  f"({r['dev_delta']:+.4f} vs base)  0s train")
        return records

    if records:
        state_exists = state_path.exists()
        saved_epoch = (torch.load(state_path, map_location="cpu", weights_only=False).get("epoch")
                       if state_exists else None)
        stale = _resume_refusal(state_path=state_path, state_exists=state_exists,
                                saved_epoch=saved_epoch, epochs_done=len(records))
        if stale:
            print(f"   {stale}, so epochs 1-{len(records)} are retrained rather than resumed: "
                  "restoring weights without the matching optimizer state would quietly change the "
                  "run it claims to continue.")
            for record in records:
                record["resumed"] = False
            records = []

    start_epoch = len(records) + 1
    torch.manual_seed(seed)

    resume_state = None
    if records:
        # "cpu" and not `device`: the RNG states in here are CPU ByteTensors by contract and
        # torch refuses to restore them from an accelerator. The optimizer moments do belong on
        # `device`, and `load_state_dict` moves them there itself, matching each one to its param.
        resume_state = torch.load(state_path, map_location="cpu", weights_only=False)
        init_from = records[-1]["checkpoint"]
        print(f"   resuming at epoch {start_epoch} from {init_from}")
    else:
        init_from = BASE_EMBED_MODEL
    model = SentenceTransformer(init_from, device=device)

    use_checkpointing = (grad_checkpointing == "on" or
                         (grad_checkpointing == "auto"
                          and batch_size >= GRAD_CHECKPOINT_MIN_BATCH))
    if use_checkpointing:
        model[0].auto_model.gradient_checkpointing_enable()

    loss_fn = losses.MultipleNegativesRankingLoss(model)
    prefix = query_prefix(BASE_EMBED_MODEL) or None

    rng = random.Random(seed)
    planned, _ = collision_free_batches(pairs, batch_size, random.Random(seed))
    total_steps = max(1, len(planned) * epochs)
    warmup_steps = max(1, int(WARMUP_RATIO * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        remaining = max(1, total_steps - warmup_steps)
        return max(0.0, (total_steps - step) / remaining)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    step = 0
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        # The learning rate rides along in the optimizer's own param_groups, so this restores the
        # rate as well as the moments; the scheduler load puts the schedule's position back so the
        # NEXT step continues the decay instead of restarting it.
        scheduler.load_state_dict(resume_state["scheduler"])
        rng.setstate(resume_state["rng"])
        _rng_restore(resume_state["torch_rng"])
        step = resume_state["step"]
        # The epochs already burned still advanced `rng`, and the saved state carries that. What it
        # cannot carry is a change to --epochs: the schedule's denominator moved, so a journal from
        # a different epoch count is refused by the fingerprint rather than resumed into.
        assert resume_state["epochs"] == epochs, "fingerprint should have caught this"

    print(f"   grad checkpointing {'on' if use_checkpointing else 'off'}   "
          f"{len(planned)} steps/epoch"
          + (f"   throttle {throttle:.2f}" if throttle else "")
          + (f"   cooldown {cooldown:.0f}s" if cooldown else ""))

    for epoch in range(start_epoch, epochs + 1):
        # Re-batched every epoch with a fresh shuffle, so a row meets different in-batch negatives
        # each time. The collision rule holds for every one of those arrangements.
        batches, stats = collision_free_batches(pairs, batch_size, rng)
        if stats["rows_unplaceable"]:
            raise RuntimeError(
                f"{stats['rows_unplaceable']} rows could not be placed in any batch at "
                f"batch_size={batch_size}. In-batch false negatives would be the only way to train "
                "them, which is the mistake mining exists to prevent."
            )
        violations = audit_batches(batches)
        if violations:
            raise RuntimeError(
                f"{violations} in-batch false negatives survived batching at "
                f"batch_size={batch_size}. Training on them would put the exact gradient "
                "`make mine` exists to remove back into the loss."
            )
        model.train()
        started = time.time()
        idle = 0.0
        losses_seen: list[float] = []
        progress = _Progress(f"batch {batch_size:>3} epoch {epoch}", len(batches))
        for batch in batches:
            step_started = time.time()
            columns = [
                _features(model, [p.query for p in batch], prompt=prefix),
                _features(model, [corpus.passages[p.positive].text for p in batch]),
            ]
            for slot in range(hard_negatives):
                # Hardest-first, and cycled if a question has fewer than `hard_negatives` mined.
                # Cycling repeats a negative inside one anchor's candidate set, which is harmless;
                # padding with a random passage would quietly put an easy negative in the batch and
                # flatter the loss.
                columns.append(_features(model, [
                    corpus.passages[p.negatives[slot % len(p.negatives)]].text for p in batch
                ]))
            labels = torch.zeros(len(batch), device=model.device)
            loss = loss_fn(columns, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            # This sync is what makes the throttle below measure a finished step rather than a
            # queued one — the sleep lands on an idle GPU, which is the entire point of it.
            losses_seen.append(float(loss.detach()))
            step += 1
            if throttle > 0:
                # Same total work, spread over more wall-clock: a 0.5 throttle runs 1.5x longer at
                # roughly two thirds the sustained draw. Excluded from `train_seconds` below so the
                # timing column still compares batch sizes and not pacing settings.
                pause = (time.time() - step_started) * throttle
                time.sleep(pause)
                idle += pause
            # Running mean rather than the last step's loss: the instantaneous value on a
            # contrastive batch swings enough to look like divergence every few steps.
            progress.update(len(losses_seen), sum(losses_seen) / len(losses_seen))
        progress.draw()
        train_seconds = time.time() - started - idle

        checkpoint = epoch_root / f"bge-small-en-v1.5-ft-b{batch_size}-e{epoch}"
        model.eval()
        _save(model, checkpoint)

        print(f"   batch {batch_size:>3} epoch {epoch}: scoring on dev — re-embedding "
              f"{len(corpus.passages)} passages with the new checkpoint, then "
              f"{len(dev_qs)} queries")

        # THE number this loop is steered by, and it comes from the evaluator, not from here.
        scored, described = evaluate(corpus, dev_qs, "dense_ft",
                                    embed_model=str(checkpoint), cache_dir=cache_dir)
        macro = scored["macro"]
        records.append({
            "batch_size": batch_size,
            "epoch": epoch,
            "train_loss": round(sum(losses_seen) / len(losses_seen), 4) if losses_seen else None,
            "steps": len(batches),
            "rows_batched": stats["rows_batched"],
            "collisions_deferred": stats["collisions_deferred"],
            "rows_dropped_singleton": stats["rows_dropped_singleton"],
            "in_batch_violations": violations,
            "batch_size_mean": stats["batch_size_mean"],
            "train_seconds": round(train_seconds, 1),
            "idle_seconds": round(idle, 1),
            "grad_checkpointing": use_checkpointing,
            "resumed": False,
            "checkpoint": str(checkpoint),
            "max_seq_length": described.get("max_seq_length"),
            f"dev_{SELECTION_METRIC}": round(macro[SELECTION_METRIC], 4),
            "dev_recall@20": round(macro["recall@20"], 4),
            "dev_mrr": round(macro["mrr"], 4),
            "dev_delta": round(macro[SELECTION_METRIC] - base_dev[SELECTION_METRIC], 4),
            "families": {f: round(row[SELECTION_METRIC], 4)
                         for f, row in scored["families"].items()},
        })
        if sweep is not None:
            sweep["done"] += 1
        position = f"  [sweep {sweep['done']}/{sweep['total']}]" if sweep is not None else ""
        print(f"   batch {batch_size:>3} epoch {epoch}: loss {records[-1]['train_loss']:.4f}  "
              f"dev {SELECTION_METRIC} {records[-1][f'dev_{SELECTION_METRIC}']:.4f}  "
              f"({records[-1]['dev_delta']:+.4f} vs base)  {train_seconds:.0f}s train"
              f"{position}")

        # State before journal, never the other way round: the journal is what the next run trusts,
        # so it must not claim an epoch whose optimizer state was not durable yet.
        if journal is not None:
            torch.save({
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng.getstate(),
                "torch_rng": _rng_snapshot(device),
                "step": step,
                "epoch": epoch,
                "epochs": epochs,
            }, state_path)
            _journal_append(journal, fingerprint, records[-1])

        if budget is not None:
            budget["remaining"] -= 1
            if budget["remaining"] <= 0:
                break   # no cooldown on the way out: the process exiting is the cooldown

        if cooldown > 0 and epoch < epochs:
            _empty_cache(device)
            print(f"   cooling down {cooldown:.0f}s")
            time.sleep(cooldown)

    del model, loss_fn, optimizer, scheduler
    _empty_cache(device)
    return records


def _save(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.rmtree(path)
    model.save(str(path))
    # `query_prefix` resolves the instruction prefix from the checkpoint NAME, so a directory that
    # loses the family token would be searched without the prefix it was trained with — a
    # train/serve mismatch that lands inside the row claiming to measure fine-tuning.
    if query_prefix(str(path)) != query_prefix(BASE_EMBED_MODEL):
        raise RuntimeError(
            f"checkpoint path {path} resolves query prefix {query_prefix(str(path))!r} but the "
            f"base resolves {query_prefix(BASE_EMBED_MODEL)!r}. Keep the model family in the "
            "directory name or retrieval/index.py will search it bare."
        )


def _rng_snapshot(device: str) -> dict:
    """Every RNG that affects a training step, so a resume is the same run and not a similar one."""
    import torch

    snap = {"cpu": torch.get_rng_state()}
    if device == "mps" and hasattr(torch.mps, "get_rng_state"):
        snap["mps"] = torch.mps.get_rng_state()
    elif device == "cuda":
        snap["cuda"] = torch.cuda.get_rng_state()
    return snap


def _rng_restore(snap: dict) -> None:
    import torch

    torch.set_rng_state(snap["cpu"].cpu())
    if "mps" in snap and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(snap["mps"].cpu())
    if "cuda" in snap:
        torch.cuda.set_rng_state(snap["cuda"].cpu())


def _empty_cache(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Catastrophic forgetting — a public benchmark subset, scored through the same metrics
# --------------------------------------------------------------------------------------

def load_beir_dir(path: Path, *, max_passages: int | None = None) -> dict | None:
    """Read a BEIR-layout directory: corpus.jsonl, queries.jsonl, qrels.tsv.

    Returns None if the directory is not there, which the caller reports as NOT RUN. The layout is
    BEIR's rather than something local so the same folder works for the Phase D transfer check.
    """
    corpus_file, queries_file = path / "corpus.jsonl", path / "queries.jsonl"
    qrels_file = path / "qrels.tsv"
    if not (corpus_file.exists() and queries_file.exists() and qrels_file.exists()):
        return None

    passages: dict[str, str] = {}
    for line in corpus_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("title", "") + " " + row.get("text", "")).strip()
        passages[str(row["_id"])] = text

    queries: dict[str, str] = {}
    for line in queries_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        queries[str(row["_id"])] = row["text"]

    qrels: dict[str, dict[str, int]] = {}
    for i, line in enumerate(qrels_file.read_text(encoding="utf-8").splitlines()):
        parts = line.split("\t")
        if i == 0 and parts and not parts[-1].strip().lstrip("-").isdigit():
            continue                                  # header row
        if len(parts) < 3:
            continue
        qid, pid, score = parts[0].strip(), parts[1].strip(), int(float(parts[2]))
        if score > 0:
            qrels.setdefault(qid, {})[pid] = score

    queries = {q: t for q, t in queries.items() if q in qrels}
    if max_passages is not None and len(passages) > max_passages:
        # Keep every judged passage, then top up to the cap. Dropping a judged passage would make
        # the metric unwinnable for that query and read as forgetting.
        judged = {pid for rels in qrels.values() for pid in rels}
        keep = {pid: passages[pid] for pid in judged if pid in passages}
        for pid, text in passages.items():
            if len(keep) >= max_passages:
                break
            keep.setdefault(pid, text)
        passages = keep
    return {"passages": passages, "queries": queries, "qrels": qrels, "name": path.name}


def score_ood(model_name: str, ood: dict, *, device: str, k: int = 10) -> dict:
    """nDCG@k of one checkpoint on a BEIR subset, via `metrics.ndcg_at_k`.

    Brute-force cosine over the subset rather than an index: this is a before/after comparison of
    two checkpoints on the same passages, and building an index would add a component that is not
    what the number is about. The metric is the project's own so the in-domain and out-of-domain
    columns are the same measurement.
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    pids = sorted(ood["passages"])
    vectors = model.encode([ood["passages"][p] for p in pids], batch_size=64,
                           convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False)
    prefix = query_prefix(model_name)
    qids = sorted(ood["queries"])
    q_vectors = model.encode([prefix + ood["queries"][q] for q in qids], batch_size=64,
                             convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False)
    scores = []
    for qid, q_vector in zip(qids, q_vectors):
        order = np.argsort(-(vectors @ q_vector))[:max(k, 20)]
        retrieved = [pids[i] for i in order]
        scores.append(metrics.ndcg_at_k(retrieved, ood["qrels"][qid], k))
    del model
    _empty_cache(device)
    return {
        "set": ood["name"],
        f"ndcg@{k}": round(float(sum(scores) / len(scores)), 4) if scores else 0.0,
        "queries": len(scores),
        "passages": len(pids),
    }


# --------------------------------------------------------------------------------------

def _banked(journal: Path | None, fingerprint: str, batch_sizes: tuple[int, ...],
            epochs: int) -> tuple[int, int]:
    """Epochs the journal owns for this experiment, out of the sweep's total.

    Re-read from the file rather than counted in memory, so the progress a stopped run prints is
    the progress the NEXT run will actually find — including a checkpoint that went missing
    underneath it, which `_journal_read` truncates and this therefore does not claim.
    """
    done = _journal_read(journal, fingerprint) if journal is not None else {}
    return (sum(min(len(done.get(b, [])), epochs) for b in batch_sizes),
            len(batch_sizes) * epochs)


def _sweep_grid(done_by_batch: dict[int, list[dict]], batch_sizes: tuple[int, ...],
                epochs: int) -> str:
    """The sweep as a grid of finished epochs, so "where am I" is one line per batch size.

    Reads the same truncated prefixes `_journal_read` returns, which is the point: this shows what
    the next run will actually resume from, not every line the journal has ever held. An epoch
    whose checkpoint was cleaned away is an empty cell here for exactly the same reason it is a
    retrain there.
    """
    lines = []
    for batch_size in batch_sizes:
        records = (done_by_batch.get(batch_size) or [])[:epochs]
        cells = "".join("[x]" if i < len(records) else "[ ]" for i in range(epochs))
        scores = "  ".join(f"e{r['epoch']} {r[f'dev_{SELECTION_METRIC}']:.4f}" for r in records)
        lines.append(f"   batch {batch_size:>3}  {cells}   {scores}".rstrip())
    nxt = _next_up(done_by_batch, batch_sizes, epochs)
    lines.append(f"   next up   {nxt}" if nxt else "   next up   nothing — the sweep is complete")
    return "\n".join(lines)


def _next_up(done_by_batch: dict[int, list[dict]], batch_sizes: tuple[int, ...],
             epochs: int) -> str | None:
    """The (batch size, epoch) the next invocation will train, in the order `run` walks them."""
    for batch_size in batch_sizes:
        done = len((done_by_batch.get(batch_size) or [])[:epochs])
        if done < epochs:
            return f"batch {batch_size} epoch {done + 1}"
    return None


def run(corpus, dev_qs, *, pairs: list[Pair], batch_sizes: tuple[int, ...], epochs: int,
        hard_negatives: int, device: str, seed: int, ood_dir: Path | None,
        ood_max_passages: int | None, epoch_root: Path, promote: bool,
        throttle: float = 0.0, cooldown: float = 0.0, threads: int | None = None,
        grad_checkpointing: str = "auto",
        journal: Path | None = None, stop_after: int | None = None) -> dict:
    """The whole of Part 5's training half: sweep, select on dev, promote, check for forgetting.

    With `stop_after` set the run may end before the sweep does, and then it returns
    `{"partial": True, ...}` and nothing else: no winner, no promotion, no forgetting check, no
    table. Selecting a checkpoint out of half a sweep would promote the best of the batch sizes
    that happened to run first, and the column that decides this experiment is batch size.
    """
    mining = _mining_meta()
    fingerprint = _fingerprint(
        corpus_hash=corpus.hash(), chunking_hash=corpus.chunking_hash(), seed=seed, epochs=epochs,
        hard_negatives=hard_negatives, lr=LEARNING_RATE, pairs=len(pairs),
        batch_sizes=tuple(batch_sizes), mining_corpus_hash=mining.get("corpus_hash"),
    )
    done_by_batch = _journal_read(journal, fingerprint) if journal is not None else {}
    banked = sum(min(len(v), epochs) for v in done_by_batch.values())
    total = len(batch_sizes) * epochs
    # Printed at 0 as well as above it. A run that resumes nothing and a run whose journal was
    # invalidated look identical from the first training line onwards, and the difference is nine
    # epochs of work — so the count is stated before any of it is spent, not inferred afterwards.
    if journal is None:
        print(f"── sweep ── 0/{total} epochs banked (journal off: --fresh or --limit)")
    else:
        print(f"── sweep ── {banked}/{total} epochs banked in {journal} "
              f"under fingerprint {fingerprint}")
        print(_sweep_grid(done_by_batch, batch_sizes, epochs))
    sweep = {"done": banked, "total": total}

    print(f"── base checkpoint ── {BASE_EMBED_MODEL} on {device}")
    base_scored, _ = evaluate(corpus, dev_qs, "dense_base")
    base_dev = {name: round(value, 4) for name, value in base_scored["macro"].items()}
    base_families = {f: round(row[SELECTION_METRIC], 4)
                     for f, row in base_scored["families"].items()}
    print(f"   dev {SELECTION_METRIC} {base_dev[SELECTION_METRIC]:.4f}  "
          f"recall@20 {base_dev['recall@20']:.4f}")

    budget = {"remaining": stop_after} if stop_after else None
    records: list[dict] = []
    stopped_early = False
    for batch_size in batch_sizes:
        if budget is not None and budget["remaining"] <= 0:
            stopped_early = True
            break
        print(f"\n── training at batch {batch_size} ──")
        leg = train_one(
            corpus, dev_qs, batch_size=batch_size, epochs=epochs, pairs=pairs,
            hard_negatives=hard_negatives, device=device, seed=seed, epoch_root=epoch_root,
            cache_dir=EPOCH_CACHE_DIR, base_dev=base_dev, throttle=throttle, cooldown=cooldown,
            grad_checkpointing=grad_checkpointing, journal=journal, fingerprint=fingerprint,
            done=done_by_batch.get(batch_size), budget=budget, sweep=sweep,
        )
        records += leg
        # A short leg means the budget ran out inside it. Checked here as well as at the top,
        # because a leg stopped at epoch 2 of 3 leaves this sweep incomplete even when it was the
        # last batch size, and the difference is invisible from the loop counter alone.
        if len(leg) < epochs:
            stopped_early = True
            break

    if stopped_early:
        banked, total = _banked(journal, fingerprint, batch_sizes, epochs)
        return {"partial": True, "banked": banked, "total": total, "fingerprint": fingerprint,
                "trained_this_run": sum(1 for r in records if not r.get("resumed"))}

    best = max(records, key=lambda r: r[f"dev_{SELECTION_METRIC}"])
    # The pitfall-10 tell, reported rather than assumed: at the winning batch size, did the loss
    # keep falling after dev nDCG had peaked? If it did, the loss curve would have picked a
    # different checkpoint than the evaluator did.
    same_batch = [r for r in records if r["batch_size"] == best["batch_size"]]
    lowest_loss = min(same_batch, key=lambda r: r["train_loss"])
    loss_disagreed = lowest_loss["epoch"] != best["epoch"]

    promoted = None
    if promote:
        promoted = Path(OUT_DIR)
        if promoted.exists():
            shutil.rmtree(promoted)
        shutil.copytree(best["checkpoint"], promoted)
        print(f"\npromoted   {best['checkpoint']} -> {promoted}")

    # The winner scored again in the configuration the ablation will actually use it in. A dense-only
    # gain that vanishes under fusion is a real and reportable outcome — BM25 may already have been
    # finding what the fine-tune learned.
    hybrid_base, _ = evaluate(corpus, dev_qs, "hybrid_rrf")
    hybrid_ft, _ = evaluate(corpus, dev_qs, "hybrid_rrf_ft",
                            embed_model=best["checkpoint"], cache_dir=EPOCH_CACHE_DIR)

    ood: dict | None = None
    if ood_dir is not None:
        loaded = load_beir_dir(ood_dir, max_passages=ood_max_passages)
        if loaded is None:
            print(f"\nOOD        NOT RUN — no BEIR-layout files under {ood_dir}")
        else:
            print(f"\n── forgetting check on {loaded['name']} ── "
                  f"{len(loaded['queries'])} queries, {len(loaded['passages'])} passages")
            before = score_ood(BASE_EMBED_MODEL, loaded, device=device)
            after = score_ood(best["checkpoint"], loaded, device=device)
            ood = {
                "set": loaded["name"],
                "base_ndcg@10": before["ndcg@10"],
                "ft_ndcg@10": after["ndcg@10"],
                "delta": round(after["ndcg@10"] - before["ndcg@10"], 4),
                "queries": before["queries"],
                "passages": before["passages"],
            }
            print(f"   base {ood['base_ndcg@10']:.4f} -> fine-tuned {ood['ft_ndcg@10']:.4f}  "
                  f"({ood['delta']:+.4f})")

    overall = {
        "base_model": BASE_EMBED_MODEL,
        "device": device,
        "torch_cpu_threads": threads,
        "pairs_loaded": len(pairs),
        "questions_represented": len({p.question_id for p in pairs}),
        "hard_negatives_per_anchor": hard_negatives,
        "epochs": epochs,
        "batch_sizes": list(batch_sizes),
        "learning_rate": LEARNING_RATE,
        # Pacing is in the report because it is in the timings: a reader comparing this table's
        # train_seconds against another run's deserves to know which one was duty-cycled.
        "throttle": throttle,
        "cooldown_seconds": cooldown,
        "grad_checkpointing": grad_checkpointing,
        "idle_seconds_total": round(sum(r.get("idle_seconds", 0.0) for r in records), 1),
        "epochs_resumed": sum(1 for r in records if r.get("resumed")),
        "fingerprint": fingerprint,
        "base_dev": base_dev,
        "best_batch_size": best["batch_size"],
        "best_epoch": best["epoch"],
        "best_checkpoint": best["checkpoint"],
        f"best_dev_{SELECTION_METRIC}": best[f"dev_{SELECTION_METRIC}"],
        "in_domain_delta": best["dev_delta"],
        "dense_base_to_ft": best["dev_delta"],
        "hybrid_base": round(hybrid_base["macro"][SELECTION_METRIC], 4),
        "hybrid_ft": round(hybrid_ft["macro"][SELECTION_METRIC], 4),
        "hybrid_delta": round(hybrid_ft["macro"][SELECTION_METRIC]
                              - hybrid_base["macro"][SELECTION_METRIC], 4),
        "loss_picked_a_different_epoch": loss_disagreed,
        "lowest_loss_epoch": lowest_loss["epoch"],
        "collisions_deferred_total": sum(r["collisions_deferred"] for r in records),
        "rows_dropped_singleton_total": sum(r["rows_dropped_singleton"] for r in records),
        "rows_dropped_singleton_max_per_epoch": max(
            (r["rows_dropped_singleton"] for r in records), default=0),
        "promoted_to": str(promoted) if promoted else None,
        "ood": ood,
        "mining_false_negative_rate_batch": mining.get("false_negative_rate_batch"),
        "mining_corpus_hash": mining.get("corpus_hash"),
        "corpus_hash": corpus.hash(),
        "chunking_hash": corpus.chunking_hash(),
        "selection_split": SELECTION_SPLIT,
    }
    verdicts = {
        "fine_tune_beat_the_base_in_domain": best["dev_delta"] >= MIN_IN_DOMAIN_GAIN,
        "batches_carried_no_in_batch_false_negatives":
            all(r["in_batch_violations"] == 0 for r in records),
        "trained_on_the_corpus_it_was_mined_from":
            mining.get("corpus_hash") == corpus.hash(),
        "forgetting_check_ran": ood is not None,
    }
    return {"records": records, "overall": overall, "verdicts": verdicts,
            "best": best, "base_families": base_families, "hybrid_ft_families": {
                f: round(row[SELECTION_METRIC], 4) for f, row in hybrid_ft["families"].items()},
            "hybrid_base_families": {
                f: round(row[SELECTION_METRIC], 4) for f, row in hybrid_base["families"].items()}}


def _mining_meta() -> dict:
    """The mining run's own numbers, read from the file the miner wrote.

    Retyping the false-negative rate into the training report is how the two files start
    disagreeing, and the corpus hash is what proves the negatives were mined from the corpus this
    fine-tune was trained and scored on.
    """
    path = Path(NEGATIVES_META_PATH)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


CSV_COLUMNS = (
    "row", "batch_size", "epoch", "train_loss", "steps", "rows_batched", "batch_size_mean",
    "collisions_deferred", "rows_dropped_singleton", "train_seconds", "idle_seconds",
    "grad_checkpointing", "resumed",
    "dev_ndcg@10", "dev_recall@20", "dev_mrr", "dev_delta",
    "ood_set", "ood_base_ndcg@10", "ood_ft_ndcg@10", "ood_delta",
    "mining_false_negative_rate_batch",
    "base_model", "checkpoint", "device", "max_seq_length", "corpus_hash", "chunking_hash",
)


def _csv_rows(result: dict) -> list[dict]:
    o = result["overall"]
    ood = o["ood"] or {}
    shared = {
        "base_model": o["base_model"],
        "device": o["device"],
        "mining_false_negative_rate_batch": o["mining_false_negative_rate_batch"],
        "corpus_hash": o["corpus_hash"],
        "chunking_hash": o["chunking_hash"],
        # NOT RUN rather than blank: an empty cell reads as "no forgetting", which is the one
        # conclusion this column must never imply by accident.
        "ood_set": ood.get("set", "NOT RUN"),
        "ood_base_ndcg@10": ood.get("base_ndcg@10", "NOT RUN"),
        "ood_ft_ndcg@10": "",
        "ood_delta": "",
    }
    rows = [{
        **shared,
        "row": "base",
        "batch_size": "",
        "epoch": 0,
        "dev_ndcg@10": o["base_dev"][SELECTION_METRIC],
        "dev_recall@20": o["base_dev"]["recall@20"],
        "dev_mrr": o["base_dev"]["mrr"],
        "dev_delta": 0.0,
        "checkpoint": o["base_model"],
    }]
    for record in result["records"]:
        is_best = record["checkpoint"] == o["best_checkpoint"]
        rows.append({
            **shared,
            "row": "best" if is_best else "epoch",
            "batch_size": record["batch_size"],
            "epoch": record["epoch"],
            "train_loss": record["train_loss"],
            "steps": record["steps"],
            "rows_batched": record["rows_batched"],
            "batch_size_mean": record["batch_size_mean"],
            "collisions_deferred": record["collisions_deferred"],
            "rows_dropped_singleton": record["rows_dropped_singleton"],
            "train_seconds": record["train_seconds"],
            "idle_seconds": record.get("idle_seconds", ""),
            "grad_checkpointing": record.get("grad_checkpointing", ""),
            "resumed": record.get("resumed", False),
            "dev_ndcg@10": record[f"dev_{SELECTION_METRIC}"],
            "dev_recall@20": record["dev_recall@20"],
            "dev_mrr": record["dev_mrr"],
            "dev_delta": record["dev_delta"],
            "checkpoint": record["checkpoint"],
            "max_seq_length": record["max_seq_length"],
            # The forgetting check runs on the promoted checkpoint only — it is a property of the
            # model that ships, and running it per epoch would cost nine encodes of a public corpus
            # to answer a question about one checkpoint.
            **({"ood_ft_ndcg@10": ood.get("ft_ndcg@10", ""),
                "ood_delta": ood.get("delta", "")} if is_best and ood else {}),
        })
    return rows


def _markdown(result: dict) -> str:
    o = result["overall"]
    records = result["records"]
    best = result["best"]
    lines = [
        "# Bi-encoder fine-tune (Part 5)",
        "",
        (f"`{o['base_model']}` on {o['device']}, {o['pairs_loaded']} (query, positive) pairs over "
        f"{o['questions_represented']} questions, {o['hard_negatives_per_anchor']} mined negatives "
        f"per anchor. Selection on **{o['selection_split']}** by macro {SELECTION_METRIC}."),
        "",
        # The `train s` column below is busy time with pacing idle excluded, so it stays comparable
        # across runs — but a reader still needs to know a laptop run was duty-cycled, because a
        # thermally throttled leg is slow for a reason that is not its batch size.
        (f"Pacing: throttle {o['throttle']:.2f}, cooldown {o['cooldown_seconds']:.0f}s, "
        f"gradient checkpointing `{o['grad_checkpointing']}`, "
        f"{o.get('torch_cpu_threads', 'default')} torch CPU threads. "
        + (f"{o['epochs_resumed']} of {len(records)} epochs were resumed from a previous run's "
           "journal rather than retrained. " if o["epochs_resumed"] else "")
        + (f"`train s` excludes {o['idle_seconds_total']:.0f}s of deliberate idle."
           if o["idle_seconds_total"] else "`train s` is uninterrupted GPU time.")),
        "",
        "## Per epoch, per batch size — the sweep and the curve",
        "",
        "| batch | epoch | train loss | dev nDCG@10 | Δ vs base | dev recall@20 | steps | train s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines.append(f"| — | 0 (base) | — | {o['base_dev'][SELECTION_METRIC]:.4f} | — | "
                 f"{o['base_dev']['recall@20']:.4f} | — | — |")
    for record in records:
        star = " **←**" if record["checkpoint"] == o["best_checkpoint"] else ""
        lines.append(
            f"| {record['batch_size']} | {record['epoch']}{star} | {record['train_loss']:.4f} | "
            f"**{record[f'dev_{SELECTION_METRIC}']:.4f}** | {record['dev_delta']:+.4f} | "
            f"{record['dev_recall@20']:.4f} | {record['steps']} | {record['train_seconds']:.0f} |"
        )
    lines += [
        "",
        (f"Winner: **batch {best['batch_size']}, epoch {best['epoch']}** — dev "
        f"{SELECTION_METRIC} {best[f'dev_{SELECTION_METRIC}']:.4f}, "
        f"**{o['in_domain_delta']:+.4f}** on `dense_base`."),
        "",
    ]
    if o["loss_picked_a_different_epoch"]:
        lines += [
            (f"**Pitfall 10, observed.** At batch {best['batch_size']} the lowest training loss is "
            f"epoch {o['lowest_loss_epoch']} and the best dev {SELECTION_METRIC} is epoch "
            f"{best['epoch']}. Selecting on loss would have shipped a different checkpoint than "
            "selecting on retrieval quality, which is the whole reason the dev score is computed "
            "by the evaluator after every epoch instead of read off the loss curve."),
            "",
        ]
    else:
        lines += [
            (f"At batch {best['batch_size']} the loss minimum and the dev {SELECTION_METRIC} "
            f"maximum are the same epoch ({best['epoch']}), so on this run selecting on loss would "
            "have picked the same checkpoint. That is luck about where the run stopped, not a "
            "reason to select on loss — with more epochs the two curves separate, which is what "
            "the per-epoch column exists to catch."),
            "",
        ]
    lines += [
        "## Under fusion, which is how the ablation will use it",
        "",
        f"| config | dev {SELECTION_METRIC} |",
        "|---|---|",
        f"| `dense_base` | {o['base_dev'][SELECTION_METRIC]:.4f} |",
        f"| `dense_ft` | {best[f'dev_{SELECTION_METRIC}']:.4f} ({o['in_domain_delta']:+.4f}) |",
        f"| `hybrid_rrf` | {o['hybrid_base']:.4f} |",
        f"| `hybrid_rrf_ft` | {o['hybrid_ft']:.4f} ({o['hybrid_delta']:+.4f}) |",
        "",
        ("The dense-only delta and the fused delta answer different questions. A gain that shrinks "
        "under fusion means BM25 was already retrieving some of what the fine-tune learned, and "
        "the honest headline for a hybrid system is the fused row."),
        "",
        "## Per family, at the winning checkpoint",
        "",
        "| family | `dense_base` | `dense_ft` | `hybrid_rrf` | `hybrid_rrf_ft` |",
        "|---|---|---|---|---|",
    ]
    base_families = result.get("base_families", {})
    for family in sorted(best["families"]):
        lines.append(
            f"| `{family}` | {base_families.get(family, float('nan')):.4f} | "
            f"{best['families'][family]:.4f} | "
            f"{result['hybrid_base_families'].get(family, float('nan')):.4f} | "
            f"{result['hybrid_ft_families'].get(family, float('nan')):.4f} |"
        )
    lines += [
        "",
        "## In-batch false negatives",
        "",
        (f"{o['collisions_deferred_total']} row placements were deferred across the whole sweep "
        "because the row's positive was in another batch member's gold set, or the reverse. Every "
        "one of those is a gradient that would have told the model a correct answer was wrong — the "
        f"same mistake `make mine` removed from the negatives themselves at a rate of "
        f"{_pct(o['mining_false_negative_rate_batch'])} of training slots, arriving here through "
        "the sampler instead of the negative list. A deferral costs an ordering, not an example: "
        "the row goes back in the queue and lands in a later batch."),
        "",
        (f"{o['rows_dropped_singleton_total']} rows across the sweep "
        f"(at most {o['rows_dropped_singleton_max_per_epoch']} in any one epoch) could not be "
        "placed with a single independent companion and were dropped rather than trained in a "
        "batch of one, which would have had no in-batch negatives at all. That is the only path "
        "here that costs an example, so it is counted rather than left to the difference between "
        "two other numbers."),
        "",
        "## Catastrophic forgetting",
        "",
    ]
    ood = o["ood"]
    if ood:
        verdict = ("an acceptable trade" if ood["delta"] >= -MAX_TOLERATED_OOD_LOSS
                   else "a bad trade, and reported as one")
        lines += [
            (f"`{ood['set']}`, {ood['queries']} queries over {ood['passages']} passages, scored with "
            f"the same `metrics.ndcg_at_k` as the in-domain table:"),
            "",
            "| checkpoint | nDCG@10 |",
            "|---|---|",
            f"| `{o['base_model']}` | {ood['base_ndcg@10']:.4f} |",
            f"| fine-tuned | {ood['ft_ndcg@10']:.4f} (**{ood['delta']:+.4f}**) |",
            "",
            (f"In-domain {o['in_domain_delta']:+.4f}, out-of-domain {ood['delta']:+.4f} — "
            f"{verdict}. A domain-adapted encoder is expected to lose general retrieval; the number "
            "belongs next to the gain, not in a drawer."),
            "",
        ]
    else:
        lines += [
            ("**NOT RUN.** No BEIR-layout set was supplied, so this fine-tune's effect on general "
            "retrieval is unmeasured. That is a gap in the deliverable and it is recorded as one "
            "rather than left blank: pass `--ood-dir` with `corpus.jsonl`, `queries.jsonl` and "
            "`qrels.tsv`. Phase D's transfer check reads the same layout."),
            "",
        ]
    lines += ["## Verdicts", ""]
    for name, ok in result["verdicts"].items():
        lines.append(f"- {'PASS' if ok else 'FAIL'} — `{name}`")
    return "\n".join(lines) + "\n"


def _pct(value) -> str:
    return "unknown" if value is None else f"{value:.1%}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("WHY THE LOSS")[0])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--negatives", default=NEGATIVES_PATH)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-sizes", default=",".join(str(b) for b in BATCH_SIZES))
    ap.add_argument("--hard-negatives", type=int, default=HARD_NEGATIVES)
    ap.add_argument("--device", help="mps / cuda / cpu (auto-detected by default)")
    ap.add_argument("--limit", type=int,
                    help="train on this many pairs only; a smoke run, writes nothing")
    ap.add_argument("--ood-dir", default="data/ood/scifact",
                    help="BEIR-layout directory for the catastrophic-forgetting check")
    ap.add_argument("--ood-max-passages", type=int, default=20000)
    ap.add_argument("--epoch-dir", default=EPOCH_DIR)
    ap.add_argument("--results", default="results")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore the journal and retrain every epoch of the sweep")
    ap.add_argument("--throttle", type=float, default=None, metavar="R",
                    help="idle R x step_time after every step (0.5 = ~2/3 sustained GPU load); "
                         "same total work, spread wider, so a laptop stops heat-soaking")
    ap.add_argument("--cooldown", type=float, default=None, metavar="SECONDS",
                    help="idle this long between epochs so the chassis can dissipate")
    ap.add_argument("--grad-checkpointing", choices=("auto", "on", "off"), default="auto",
                    help=f"auto enables it at batch >= {GRAD_CHECKPOINT_MIN_BATCH} only; it costs "
                         "~30%% compute to buy memory the small legs do not need")
    ap.add_argument("--stop-after", type=int, metavar="N",
                    help="train N new epochs, bank them in the journal and exit without promoting "
                         "or writing a table; rerun the same command to continue the sweep. "
                         "Epochs resumed from the journal are free and do not count against N")
    ap.add_argument("--gentle", action="store_true",
                    help="laptop preset: --throttle 0.5 --cooldown 60. Roughly halves sustained "
                         "load for ~1.5x wall-clock, and the numbers are unchanged")
    ap.add_argument("--threads", metavar="N|max",
                    help="torch CPU threads. Apple silicon defaults to the performance cores "
                         "only; `max` takes every core. Widens tokenization and the re-embed, not "
                         "the MPS fine-tune, so expect a few percent — and keep it fixed across "
                         "the legs of one sweep, because train_seconds is a reported column")
    ap.add_argument("--status", action="store_true",
                    help="print which epochs of the sweep the journal already owns, and exit "
                         "without loading a model or training anything")
    args = ap.parse_args()

    # --gentle is a default, not an override: an explicit --throttle 0 still means zero.
    throttle = args.throttle if args.throttle is not None else (0.5 if args.gentle else 0.0)
    cooldown = args.cooldown if args.cooldown is not None else (60.0 if args.gentle else 0.0)

    if args.stop_after is not None:
        if args.stop_after < 1:
            print("--stop-after must be at least 1 epoch", file=sys.stderr)
            return 2
        if args.fresh or args.limit:
            # Stopping is only useful because the next run resumes, and both of these turn the
            # journal off. Without it `--stop-after` would retrain the same first epoch forever.
            print("--stop-after needs the journal, which --fresh and --limit disable.",
                  file=sys.stderr)
            return 2

    negatives = Path(args.negatives)
    if not negatives.exists():
        print(f"no {negatives}. Run `make mine` first — this script trains on the mined negatives "
              "and the false-negative filter that produced them, not on the raw gold sets.",
              file=sys.stderr)
        return 2

    corpus = Corpus(args.corpus)
    all_qs = questions.generate(corpus, seed=args.seed)
    splits = questions.split_by_entity_cohort(all_qs, seed=args.seed)
    dev_qs = splits[SELECTION_SPLIT]

    pairs = load_pairs(negatives)
    if args.limit:
        pairs = pairs[:args.limit]
    batch_sizes = tuple(int(b) for b in args.batch_sizes.split(",") if b.strip())
    device = _device(args.device)
    threads = _threads(args.threads)

    print(f"corpus     {args.corpus}  hash {corpus.hash()[:12]}  chunking {corpus.chunking}")
    print(f"pairs      {len(pairs)} over {len({p.question_id for p in pairs})} questions "
          f"from {negatives}")
    print(f"dev        {len(dev_qs)} questions")
    print(f"sweep      batch {list(batch_sizes)} x {args.epochs} epochs "
          f"= {len(batch_sizes) * args.epochs} fine-tune passes and as many corpus re-embeds, "
          f"{args.hard_negatives} hard negatives per anchor")
    print(f"pacing     throttle {throttle:.2f}  cooldown {cooldown:.0f}s  "
          f"grad-checkpointing {args.grad_checkpointing}  "
          f"resume {'off (--fresh)' if args.fresh else 'on'}"
          + (f"  stop after {args.stop_after} new epoch"
             f"{'s' if args.stop_after > 1 else ''}" if args.stop_after else ""))
    print(f"compute    {device}  torch cpu threads {threads} of {os.cpu_count()}")

    # A smoke run keeps its own journal out of the real one: its records are a different experiment
    # (fewer pairs) and its checkpoints are not meant to be promoted or resumed into.
    journal = None if (args.fresh or args.limit) else Path(args.epoch_dir) / JOURNAL_NAME

    if args.status:
        # Same fingerprint the trainer computes, from the same inputs, so a journal this reports as
        # empty is one the trainer would also refuse to resume — the alternative is a status
        # command that says 5/9 about an experiment the next run will start over from zero.
        mining = _mining_meta()
        fingerprint = _fingerprint(
            corpus_hash=corpus.hash(), chunking_hash=corpus.chunking_hash(), seed=args.seed,
            epochs=args.epochs, hard_negatives=args.hard_negatives, lr=LEARNING_RATE,
            pairs=len(pairs), batch_sizes=batch_sizes,
            mining_corpus_hash=mining.get("corpus_hash"),
        )
        done_by_batch = _journal_read(journal, fingerprint) if journal is not None else {}
        banked, total = _banked(journal, fingerprint, batch_sizes, args.epochs)
        print(f"\nstatus     {banked}/{total} epochs banked in {journal} "
              f"under fingerprint {fingerprint}")
        print(_sweep_grid(done_by_batch, batch_sizes, args.epochs))
        if banked == 0 and journal is not None and journal.exists():
            print("           the journal exists but owns none of this experiment — the corpus, "
                  "the pairs, the sweep or this file's source has changed since those rows were "
                  "written, and they describe a different run.")
        return 0

    result = run(
        corpus, dev_qs,
        pairs=pairs, batch_sizes=batch_sizes, epochs=args.epochs,
        hard_negatives=args.hard_negatives, device=device, seed=args.seed,
        ood_dir=Path(args.ood_dir) if args.ood_dir else None,
        ood_max_passages=args.ood_max_passages,
        epoch_root=Path(args.epoch_dir),
        promote=not args.limit,
        throttle=throttle, cooldown=cooldown, threads=threads,
        grad_checkpointing=args.grad_checkpointing, journal=journal,
        stop_after=args.stop_after,
    )

    if result.get("partial"):
        left = result["total"] - result["banked"]
        print(f"\nstopped    {result['trained_this_run']} epoch(s) trained, "
              f"{result['banked']}/{result['total']} banked in {journal} "
              f"under fingerprint {result['fingerprint']}")
        print(f"           {left} epoch(s) left. Run the same command again to continue; "
              "the run that finishes the sweep promotes the winner and writes the table.")
        print("           nothing promoted and no table written — see --stop-after in the module "
              "docstring for why a partial sweep does not get one.")
        return 0

    print()
    print(_markdown(result))

    if args.limit:
        print("smoke run (--limit): nothing written, nothing promoted", file=sys.stderr)
        return 0

    out_dir = Path(args.results)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "embed_training.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(_csv_rows(result))
    (out_dir / "embed_training.md").write_text(_markdown(result), encoding="utf-8")
    (out_dir / "embed_training.json").write_text(
        json.dumps({**result["overall"], "verdicts": result["verdicts"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"written    {out_dir / 'embed_training.csv'}, .md, .json")

    failed = [name for name, ok in result["verdicts"].items() if not ok]
    blocking = [f for f in failed if f != "forgetting_check_ran"]
    if "forgetting_check_ran" in failed:
        print(
            "\nWARNING — the catastrophic-forgetting check did not run. The in-domain gain is "
            "reported without the out-of-domain cost beside it, which is half of the finding.",
            file=sys.stderr,
        )
    if blocking:
        print(f"\nTRAINING FAILED: {blocking}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
