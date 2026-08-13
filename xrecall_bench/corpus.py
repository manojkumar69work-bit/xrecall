"""The corpus generator, and the single source of truth for relevance.

Deterministic from a seed: same seed produces a byte-identical corpus, asserted in tests and
hashed into `results/corpus_hash.json`. Every number downstream is only meaningful relative to
that hash, so the generator is versioned and the hash is re-asserted after any change to it.

Provenance is written in from the first line, not retrofitted. Each generated fact records
which passages state or imply it; questions are generated *from facts*; therefore the gold
passage set is known by construction and no one ever annotates anything.

THE INTEGRITY RULE FOR THIS FILE
--------------------------------
`relevant_passages(question)` is the *only* relevance function in the project. The negative
miner imports it. The evaluator imports it. The leaderboard imports it. The moment mining
excludes candidates by one definition while eval scores by another, the fine-tuning delta you
report is measuring the disagreement between two functions rather than a model improving —
and it looks exactly like a model that didn't learn anything.

UNITS ARE THE PROVENANCE ANCHOR, NOT PASSAGES
---------------------------------------------
The spec's `Fact.passage_ids` cannot be what the generator writes down, because passage ids are
a function of the chunking config and the chunking config is not frozen until the Part 2 sweep
has run. If provenance pointed at passage ids directly, the sweep — six configurations over the
same corpus — would invalidate the labels it is being scored with.

So the generator emits **units**: the atomic, indivisible pieces of text it wrote a fact into —
one runbook step, one postmortem section, one chat message, one changelog line. `Fact.unit_ids`
is the durable provenance and it is written at render time. `Fact.passage_ids` is *derived* by
`Corpus`, at load, by chunking the units and projecting unit ids onto the passages that contain
them. Everything downstream still reads `passage_ids` exactly as the spec describes; the chunking
sweep just re-projects instead of corrupting.

This also makes the structural chunking rule (Part 2) enforceable rather than aspirational: a
unit is the thing that must never be split, so "never split a numbered step or a code block"
is a property of the data model instead of a regex that has to get it right.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from random import Random
from typing import Any

from . import graph
from .graph import Catalog, Service

# Bump on any change to generation logic. A corpus hash is only comparable within a version.
GENERATOR_VERSION = "0.1.0"

# Frozen "now" — the temporal family does date arithmetic and it must be reproducible.
#
# Set to X-World's FROZEN_NOW, not the spec's 2026-08-01. Two reasons, and the second is the one
# that would have cost a week: (a) the Part 10 bridge serves this corpus into X-World's frozen
# eval, and two different "now"s would make freeze windows and rotation coverage disagree between
# the retrieved passage and the tool result the agent sees; (b) 2026-08-01 is a Saturday, and
# X-World moved off it precisely because a weekend clock makes every business-hours rotation
# out-of-hours and collapses a policy branch.
FROZEN_NOW = date(2026, 8, 5)
FROZEN_NOW_TS = "2026-08-05T14:30:00Z"

TS_FMT = "%Y-%m-%dT%H:%M:%SZ"

# How far back the corpus's history reaches. 18 months gives the temporal family room for
# quarter-scale windows while keeping ~50 changelog entries per service dense enough that a
# two-incident window contains a handful of changes rather than zero or forty.
HISTORY_DAYS = 540


# --------------------------------------------------------------------------------------
# Stores (Part 2). Target 8-12k passages: large enough that retrieval is a real problem,
# small enough to re-index in minutes on an M4.
# --------------------------------------------------------------------------------------

STORE_TARGETS = {
    "services":   60,     # tier, owner, rotation, dependency edges (the DAG in graph.py)
    "runbooks":   120,    # single-hop lookups — and the near-duplicate trap
    "postmortems": 400,   # timeline, root cause, contributing factors, action items
    "changelog":  3000,   # deploys / config changes / migrations, timestamped
    "alerts":     200,    # definitions + firing history, ties symptoms to services
    "threads":    600,    # noisy chat transcripts — where BM25 loses and dense wins
    "policies":   4,      # reused verbatim from X-World: change mgmt, alerting, paging, capacity
}

STORES = tuple(STORE_TARGETS)

# The two decisions that make or break the corpus:
#
# 1. NEAR-DUPLICATES. Each procedural runbook is generated for 3-5 services with near-identical
#    wording and DIFFERENT correct values — thresholds, queue names, escalation targets. This is
#    what makes off-the-shelf embeddings visibly fail, what makes hard-negative mining produce
#    real negatives, and what makes the fine-tuning delta worth reporting. Without it BM25 scores
#    ~0.9 nDCG and there is no project. Check this at the end of week 2, not week 5.
#
# 2. THREADS ARE DELIBERATELY NOISY. Misspellings, abbreviations, the answer stated once in
#    passing in a reply. Runbooks are keyword-rich so BM25 handles them; threads are the
#    opposite. That asymmetry is what makes the hybrid ablation produce different rows instead
#    of three copies of the same number.
NEAR_DUPLICATE_FANOUT = (3, 5)

# The fanout siblings of a procedure are drawn from ONE cohort. A procedure whose near-identical
# variants straddled train and test would make the hard negatives mined for a train question be
# test-cohort passages — so the fine-tuned encoder would train on test entity names while every
# entity-disjointness assertion in the project still passed. Cohort-local fanout closes that door
# without weakening the trap: the siblings are near-identical because the template is shared, not
# because the services are related.
FANOUT_WITHIN_COHORT = True


@dataclass
class Fact:
    """One atomic fact, and every passage that carries it.

    `passage_ids` IS the gold label. It is populated by the generator at the moment the fact is
    rendered into text — never later, never by hand.

    Two-level provenance, per the module docstring: `unit_ids` is what the generator writes (a
    unit is an indivisible piece of rendered text); `passage_ids` is projected from it by
    `Corpus._project_provenance` under the active chunking. Read `passage_ids`; write `unit_ids`.
    """

    fact_id: str
    kind: str                          # threshold | owner | dependency | root_cause | action_item | ...
    subject: str                       # entity id, resolvable against the service catalog
    value: Any
    unit_ids: list[str] = field(default_factory=list)      # durable provenance, chunking-independent
    passage_ids: list[str] = field(default_factory=list)   # derived at load — the gold label
    valid_from: str | None = None      # temporal family needs this (ISO date)
    valid_to: str | None = None
    split: str = ""                    # cohort of `subject`; questions inherit it


@dataclass
class Unit:
    """An indivisible piece of rendered text: one step, one section, one message, one line.

    The chunker may group units and may never split one. That is the whole of the Part 2
    structural rule, expressed as a data model rather than as a heuristic over markdown.
    """

    unit_id: str
    doc_id: str
    store: str
    text: str
    kind: str                            # step | section | message | entry | clause | card
    heading_path: tuple[str, ...] = ()
    entity_ids: list[str] = field(default_factory=list)   # written by the generator; graph verifies


@dataclass
class Passage:
    """A chunk as it will be indexed. `entity_ids` is filled by graph.link_entities()."""

    passage_id: str
    store: str
    text: str
    entity_ids: list[str] = field(default_factory=list)
    source_doc: str = ""
    heading_path: tuple[str, ...] = ()  # non-empty under structure-aware chunking
    unit_ids: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Chunking (Part 2). Sweep once, early, on the BM25 + off-the-shelf-dense baseline.
# Freeze the winner. NEVER re-tune after training starts — a chunking change invalidates
# every mined negative and every checkpoint (pitfall 5).
# --------------------------------------------------------------------------------------

CHUNKING_GRID = [
    {"size": s, "overlap": o} for s in (256, 512, 1024) for o in (0.0, 0.15)
] + [{"structure_aware": True}]

# Provisional until the Part 2 sweep runs and picks a winner. Structure-aware with a 512-token
# budget, because units are already the structural boundaries. Recorded in results/corpus_hash.json
# next to the passage count, so the count is never mistaken for a property of the corpus itself.
PROVISIONAL_CHUNKING = {"structure_aware": True, "size": 256, "overlap": 0.0}

# Token counting without a tokenizer, because `xrecall_bench` must import without torch. Used only
# to *group* units, never to truncate one. The real check — no tokenized chunk exceeds the encoder's
# max_seq_length — belongs to `Index._assert_no_truncation` (pitfall 4) and runs with the actual
# tokenizer.
#
# CALIBRATED, not assumed. The usual four-characters-per-token approximation is English prose; this
# corpus is markdown full of identifiers, backticked expressions and dates, which tokenize far more
# densely. Measured over all 11,764 units with the base encoder's own tokenizer: median 2.81
# chars/token, minimum 1.78. At 4 the estimator under-counted by enough that 57 passages exceeded a
# 256-token limit and would have been silently truncated — the check caught it on its first run.
#
# 3 is the largest round value that leaves zero violations with margin (max observed 231 real tokens
# under a 256-token budget, +5% passages versus 4). It stays char-based on purpose: a layout that
# depended on the real tokenizer would make passage ids depend on whether transformers is installed,
# and the released benchmark must chunk identically either way.
# `test_no_passage_exceeds_the_encoder_limit` re-measures this whenever the retrieval extra is
# installed, so a base-model change cannot quietly invalidate the calibration.
CHARS_PER_TOKEN = 3

# Unit kinds that always become one passage each, regardless of chunk size. This is not a
# count-inflation trick; it is a correctness requirement, and it is the subtlest thing in this file.
#
# Families 4 and 7 answer with ID sets — change ids, action-item ids. A passage holding eleven
# consecutive changelog entries carries eleven `change` facts, so under fact-level relevance it is
# gold for any question about any of them. A retriever that found the wrong entry inside the right
# passage would score a hit, and family 4's recall would measure "did you find the neighbourhood"
# while the reported claim is "did you find the change".
#
# The same argument applies to action items, and it bites harder: with every item of an incident
# in one section, family 7's "list every action item across a quarter" had a median gold set of
# TWO passages. The family whose stated purpose is to kill shallow k was winnable at k=2, and
# nothing about the numbers would have looked wrong.
#
# The rule is therefore on the unit KIND, not the store: whenever a family's answer enumerates
# ids, the id-bearing unit is the retrieval target and may not be merged with its neighbours. The
# chunk-size sweep does not apply to these, and the README says so next to the chunking table.
ATOMIC_UNIT_KINDS = ("entry", "item")


def chunk(doc: str, *, size: int = 512, overlap: float = 0.0, structure_aware: bool = False):
    """Split a document into passages.

    Structure-aware variant: split runbooks on headings, and NEVER split a markdown list item,
    a numbered step, or a code block. If one step exceeds the target size, overflow the chunk
    rather than cut the unit. A chunk ending mid-command at `sudo systemctl restart` retrieves
    for nothing; one carrying the full command and its expected output is an asset.

    Expect this variant to win the sweep. Report the size distribution it produces — variable
    length chunks change what batch sizes and sequence budgets mean downstream.

    Text-in/text-out entry point, kept for callers holding a raw document (the Part 8 transfer
    check reads real public postmortems, which have no units). Inside this corpus, chunking runs
    over units instead — see `chunk_units`, which cannot split a step because a step is one unit.
    """
    units = [
        Unit(unit_id=f"raw#u{i}", doc_id="raw", store="raw", text=block, kind="section")
        for i, block in enumerate(_split_markdown_blocks(doc))
    ]
    return chunk_units(units, size=size, overlap=overlap, structure_aware=structure_aware)


def _split_markdown_blocks(doc: str) -> list[str]:
    """Blank-line blocks, except that fenced code blocks stay whole."""
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    for line in doc.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not line.strip() and not in_fence:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def chunk_units(
    units: list[Unit],
    *,
    size: int = 512,
    overlap: float = 0.0,
    structure_aware: bool = False,
    atomic_kinds: tuple[str, ...] = ATOMIC_UNIT_KINDS,
) -> list[Passage]:
    """Group consecutive units of one document into passages. Never splits a unit.

    Units whose `kind` is in `atomic_kinds` become one passage each and never merge with a
    neighbour, regardless of the size budget — see ATOMIC_UNIT_KINDS for why that is a
    correctness requirement rather than a tuning choice.

    `structure_aware` additionally refuses to group units from different heading paths, which is
    what keeps "step 4 of the cache procedure" out of the same passage as "escalation contacts".
    `overlap` repeats trailing units of the previous passage at the head of the next; it is a
    unit-level overlap rather than a token-level one, which is the only kind that can exist when
    units are indivisible.
    """
    if not units:
        return []
    budget = max(1, size) * CHARS_PER_TOKEN
    doc_id = units[0].doc_id
    store = units[0].store

    # Structure-aware packs whole *heading groups* and only ever splits at a group boundary or,
    # inside an oversized group, between units. Note what this is NOT: it is not "one passage per
    # heading". Refusing to merge two small adjacent sections would produce 80-token passages and
    # a passage count that says more about the document's heading density than about the chunk
    # size being swept. Splitting is constrained; merging is not.
    #
    # Plain (non-structure-aware) chunking treats every unit as its own group, which reduces to
    # greedy budget packing — still never splitting a unit, because a unit is indivisible by
    # construction. That is the one way this differs from a token-count chunker, and it is why
    # the sweep's structure-aware row is a comparison of *grouping* rather than of "does it cut
    # step 4 in half" (nothing here ever can).
    # `solo` groups are the atomic-kind units: their own group, and never merged with a neighbour.
    groups: list[list[Unit]] = []
    solo: list[bool] = []
    for unit in units:
        is_atomic = unit.kind in atomic_kinds
        mergeable = (
            structure_aware and groups and not is_atomic and not solo[-1]
            and unit.heading_path == groups[-1][-1].heading_path
        )
        if mergeable:
            groups[-1].append(unit)
        else:
            groups.append([unit])
            solo.append(is_atomic)

    packed: list[list[Unit]] = []
    current: list[Unit] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if current:
            packed.append(current)
            carry = _overlap_carry(current, overlap)
            current = list(carry)
            current_chars = sum(len(u.text) + 1 for u in current)

    for group, is_solo in zip(groups, solo):
        group_chars = sum(len(u.text) + 1 for u in group)
        if is_solo:
            # Emit alone. Flushing first and after is what makes it atomic — otherwise a small
            # entry would be swept into whichever passage happened to be open.
            if current:
                packed.append(current)
                current, current_chars = [], 0
            packed.append(list(group))
            continue
        if current and current_chars + group_chars > budget:
            flush()
        if group_chars > budget:
            # Oversized group: split between units, never inside one. A single unit larger than
            # the budget overflows its passage rather than being cut — the Part 2 rule, and the
            # reason a chunk never ends mid-command at `sudo systemctl restart`.
            for unit in group:
                unit_chars = len(unit.text) + 1
                if current and current_chars + unit_chars > budget:
                    flush()
                current.append(unit)
                current_chars += unit_chars
        else:
            current.extend(group)
            current_chars += group_chars
    if current:
        packed.append(current)

    passages: list[Passage] = []
    groups = packed
    for i, group in enumerate(groups):
        passages.append(
            Passage(
                passage_id=f"{doc_id}#p{i}",
                store=store,
                text="\n".join(u.text for u in group),
                source_doc=doc_id,
                heading_path=group[0].heading_path,
                unit_ids=[u.unit_id for u in group],
            )
        )
    return passages


def _overlap_carry(group: list[Unit], overlap: float) -> list[Unit]:
    if overlap <= 0 or len(group) < 2:
        return []
    n = max(1, round(len(group) * overlap))
    return group[-n:]


# ======================================================================================
# Generation
# ======================================================================================

# ── Runbook procedures. The near-duplicate trap lives here. ────────────────────────────
#
# Twelve archetypes, each rendered under two subsystem variants, giving 24 distinct procedures.
# Every procedure fans out over 3-5 cohort-local services with IDENTICAL wording and DIFFERENT
# values in the slots. The wording being identical is the point: it is what makes an
# off-the-shelf embedding return all five siblings with near-equal cosine and get the right one
# by luck, and what makes a mined negative genuinely hard rather than merely unrelated.

PROCEDURE_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "slug": "drain-queue",
        "title": "Draining the {queue} backlog on {service}",
        "steps": (
            ("Confirm the backlog is real before draining. Check the depth on {queue} and compare "
            "it against the paging threshold of {threshold} messages. Below that number the "
            "backlog will clear on its own and draining only hides the cause."),
            ("Announce the drain in the incident channel and note the current depth. A drain that "
            "nobody recorded is indistinguishable from message loss when the timeline is "
            "reconstructed later."),
            ("Pause the consumer group so that new work stops arriving mid-drain:\n"
            "```\nopsctl consumer pause --service {service} --queue {queue} --wait {wait}s\n```"),
            ("Drain in batches of {batch} and watch the consumer lag after each batch. If lag "
            "stops falling, stop draining and escalate rather than continuing blind."),
            ("Resume the consumer group and confirm depth falls below {threshold} within two "
            "polling intervals."),
            ("If depth has not fallen below {threshold} after the drain, escalate to {escalate}. "
            "Do not silence the backlog alert to buy time — see the alerting policy."),
        ),
    },
    {
        "slug": "rotate-credentials",
        "title": "Rotating the {secret} credential for {service}",
        "steps": (
            ("Verify that the credential is actually expiring. Rotating a healthy credential is a "
            "self-inflicted outage and is the most common cause of failed rotations."),
            ("Stage the new credential alongside the old one in {secret}. Both must be valid "
            "simultaneously for at least {wait} seconds or in-flight requests fail."),
            ("Roll the deployment one replica at a time:\n"
            "```\nopsctl secret roll --service {service} --path {secret} --max-surge 1\n```"),
            ("Watch the auth error rate. Above {threshold} errors per minute, halt the roll and "
            "revert to the staged old credential."),
            ("Once every replica reports the new credential, revoke the old one. Leaving it live "
            "means the next rotation has two unknown consumers instead of zero."),
            "Record the rotation against the change ticket and hand the audit line to {escalate}.",
        ),
    },
    {
        "slug": "failover-primary",
        "title": "Failing over the {store} primary for {service}",
        "steps": (
            ("Check replication lag first. Failing over with lag above {threshold} seconds loses "
            "the difference, and the loss is silent."),
            "Freeze writes at the edge and confirm the write rate reaches zero before promoting.",
            ("Promote the replica:\n"
            "```\nopsctl {store} failover --service {service} --confirm-lag {threshold}\n```"),
            ("Repoint the connection pool and wait {wait} seconds for the old primary to be fenced. "
            "An unfenced old primary accepting writes is a split brain and the reconciliation is "
            "manual."),
            "Verify read-after-write on a canary key before restoring edge writes.",
            ("File the failover with {escalate} within the hour; the capacity policy requires the "
            "replica be rebuilt before the next one."),
        ),
    },
    {
        "slug": "clear-cache",
        "title": "Clearing the {store} cache for {service}",
        "steps": (
            ("Establish that stale entries are the symptom. A cold cache costs {threshold} ms at "
            "p99 for the first {wait} seconds and that cost is worse than most staleness."),
            ("Invalidate by key prefix rather than flushing the keyspace. A full flush on {service} "
            "moves the load straight onto its upstream."),
            ("Run the scoped invalidation:\n"
            "```\nopsctl cache invalidate --service {service} --prefix {queue} --dry-run\n```"),
            ("Re-run without `--dry-run` once the key count looks sane. A prefix that matches "
            "everything is the classic mistake here."),
            "Warm the top {batch} keys before returning traffic, and hold p99 under {threshold} ms.",
            "If p99 stays above {threshold} ms for more than {wait} seconds, escalate to {escalate}.",
        ),
    },
    {
        "slug": "rebuild-index",
        "title": "Rebuilding the {store} index for {service}",
        "steps": (
            ("Rebuild into a shadow index; never in place. An in-place rebuild on {service} serves "
            "partial results for the whole build and nothing reports an error."),
            ("Size the build. Below {threshold} documents the rebuild finishes inside one polling "
            "interval; above it, open a maintenance window first."),
            ("Start the shadow build:\n"
            "```\nopsctl index build --service {service} --target shadow --batch {batch}\n```"),
            ("Compare document counts between shadow and live. A gap larger than {batch} documents "
            "means the source query is wrong, not the index."),
            "Swap the alias, then hold the old index for {wait} seconds so a bad swap is revertible.",
            "Notify {escalate} of the swap so the alerting baseline is re-cut.",
        ),
    },
    {
        "slug": "scale-out",
        "title": "Scaling out {service} under {store} pressure",
        "steps": (
            ("Check the replica floor and cap before touching anything. {service} may not go below "
            "its SLO floor, and scaling above the cap is refused by the capacity policy."),
            ("Confirm the bottleneck is {store} and not a saturated critical upstream. Scaling a "
            "service whose upstream is already at cap moves the queue, not the load."),
            ("Scale in one step:\n"
            "```\nopsctl scale --service {service} --replicas +{batch} --reason capacity\n```"),
            ("Hold for {wait} seconds and confirm p99 falls below {threshold} ms. If it does not, "
            "the extra replicas are contending, not helping."),
            "Record the new replica count against the change ticket.",
            ("If p99 is still above {threshold} ms at the cap, escalate to {escalate} rather than "
            "raising the cap in place."),
        ),
    },
    {
        "slug": "restart-pods",
        "title": "Rolling restart of {service} in the {region} region",
        "steps": (
            ("Confirm a restart is the remedy. A crash-looping replica restarted without a cause is "
            "back in {wait} seconds and the loop is now hidden."),
            "Check that at least {batch} healthy replicas remain throughout, and never fewer.",
            ("Roll with a surge of one:\n"
            "```\nopsctl rollout restart --service {service} --region {region} --max-unavailable 1\n```"),
            "Watch the error rate; above {threshold} errors per minute, pause the rollout.",
            ("Confirm every replica reports the same build after the roll. A mixed-build fleet is "
            "the reason the next bug report will be unreproducible."),
            "Escalate to {escalate} if any replica fails to come back after two attempts.",
        ),
    },
    {
        "slug": "rollback-release",
        "title": "Rolling back a {store} release on {service}",
        "steps": (
            ("Identify the target build and confirm it passed CI. Rolling back to a build that "
            "failed CI is refused by the change-management policy."),
            ("Check for an intervening schema migration. A rollback across a migration on {service} "
            "requires the migration be reversed first and that is not this procedure."),
            ("Roll back:\n"
            "```\nopsctl rollback --service {service} --to {version} --reason incident\n```"),
            ("Watch the error rate for {wait} seconds. Above {threshold} errors per minute the "
            "rollback is not the fix and something else changed."),
            "Confirm every replica reports {version} before declaring the rollback complete.",
            "Notify {escalate} and record the rollback on the incident timeline.",
        ),
    },
    {
        "slug": "replay-dlq",
        "title": "Replaying the {queue} dead-letter queue for {service}",
        "steps": (
            ("Read a sample before replaying. Replaying poison messages re-triggers the failure and "
            "the second failure is harder to diagnose than the first."),
            ("Count the queue. Above {threshold} messages, replay in batches of {batch} or the "
            "consumer will be starved of live traffic."),
            ("Replay:\n"
            "```\nopsctl dlq replay --service {service} --queue {queue} --batch {batch}\n```"),
            ("Watch the re-failure rate. If more than one in ten re-fails, stop; the fix is not "
            "deployed yet."),
            ("Confirm the dead-letter queue is empty and the live consumer lag is under {wait} "
            "seconds."),
            "If messages re-fail after two replays, escalate to {escalate} with a sample payload.",
        ),
    },
    {
        "slug": "expand-disk",
        "title": "Expanding the {store} volume for {service}",
        "steps": (
            ("Confirm the volume is genuinely full and not held by deleted-but-open files. The "
            "second case is freed by a restart and needs no expansion."),
            ("Expansion is one-way. Confirm the new size against the capacity policy before "
            "committing; {service} cannot be shrunk afterwards."),
            ("Expand:\n"
            "```\nopsctl volume expand --service {service} --store {store} --to {batch}Gi\n```"),
            "Grow the filesystem and confirm free space exceeds {threshold} percent.",
            "Hold for {wait} seconds and confirm the disk-pressure alert clears on its own.",
            "Record the new size with {escalate} so the cost review picks it up.",
        ),
    },
    {
        "slug": "rotate-certificates",
        "title": "Rotating TLS certificates for {service} at the {region} edge",
        "steps": (
            ("Check the expiry. Anything inside {threshold} days must rotate now; anything outside "
            "it should wait for the next scheduled rotation."),
            ("Stage the new chain and verify it against the {region} edge before serving it. An "
            "incomplete chain fails only for a subset of clients, which is the worst failure mode."),
            ("Deploy the chain:\n"
            "```\nopsctl cert deploy --service {service} --region {region} --verify-chain\n```"),
            "Confirm the handshake error rate stays under {threshold} per minute during the roll.",
            ("Keep the previous chain available for {wait} seconds so a bad chain is revertible "
            "without a rebuild."),
            "Hand the new expiry date to {escalate} for the rotation calendar.",
        ),
    },
    {
        "slug": "throttle-ingress",
        "title": "Throttling ingress to {service} during {store} saturation",
        "steps": (
            ("Confirm the saturation is upstream of the throttle. Throttling in front of a healthy "
            "service just moves the errors to the client."),
            ("Set the limit from the measured capacity, not from the current rate: {threshold} "
            "requests per second is the point at which {service} degrades."),
            ("Apply the limit:\n"
            "```\nopsctl ingress throttle --service {service} --rps {threshold} --ttl {wait}s\n```"),
            ("Watch the shed rate. Shedding more than {batch} percent means the limit is too low "
            "and the throttle is now the outage."),
            ("Remove the limit as soon as the upstream recovers. A forgotten throttle is a latent "
            "capacity cut that nobody will find until peak."),
            "Escalate to {escalate} if the limit must stay in place past its TTL.",
        ),
    },
)

SUBSYSTEM_VARIANTS: tuple[tuple[str, str], ...] = (
    ("primary path", "primary"),
    ("replica path", "replica"),
)

STORE_WORDS = ("postgres", "redis", "kafka", "elastic", "s3", "mysql")
REGIONS = ("eu-west-1", "us-east-1", "ap-south-1", "us-west-2")
SECRET_PATHS = ("kv/db/primary", "kv/api/signing", "kv/queue/consumer", "kv/edge/tls")

# Value pools for the near-duplicate slots. Siblings of one procedure draw WITHOUT replacement,
# so no two near-identical runbooks share a threshold — that is what makes the disambiguation
# question have exactly one correct answer.
THRESHOLD_POOL = (25, 40, 60, 75, 90, 120, 150, 180, 220, 260, 300, 350, 420, 500, 640, 800)
BATCH_POOL = (5, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80)
WAIT_POOL = (15, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600)

# ── Postmortems ───────────────────────────────────────────────────────────────────────
ROOT_CAUSES = (
    "an unbounded retry loop in the client library amplified a transient upstream error",
    "a connection pool sized for the old replica count exhausted under normal traffic",
    "a config change disabled the circuit breaker without changing any code",
    "a schema migration held an exclusive lock for the duration of the backfill",
    "a cache stampede after a scheduled invalidation overwhelmed the upstream",
    "clock skew between two nodes invalidated every signed token for four minutes",
    "a dependency upgrade changed a default timeout from thirty seconds to three",
    "log volume from a debug flag filled the volume and stalled the writer",
    "an unindexed query became a table scan once the table crossed ten million rows",
    "a health check probed a static file rather than the dependency it was meant to cover",
    "back-pressure was dropped rather than propagated, so the queue absorbed the failure",
    "a canary was promoted before its error budget window had closed",
)

SIGNATURES = (
    "`ConnectionPoolExhausted: no free connection after 3000ms`",
    "`context deadline exceeded (Client.Timeout awaiting headers)`",
    "`panic: send on closed channel` in the consumer goroutine",
    "`SequelizeConnectionAcquireTimeoutError` on every write path",
    "`java.lang.OutOfMemoryError: GC overhead limit exceeded`",
    "`upstream connect error or disconnect/reset before headers`",
    "`ERROR: canceling statement due to lock timeout`",
    "`TooManyRequests: rate exceeded` from the edge, not the origin",
    "`ssl handshake failure: unable to get local issuer certificate`",
    "`Broker: Not enough in-sync replicas` on produce",
    "`redis: connection pool timeout` under normal read volume",
    "`503 no healthy upstream` while every replica reported ready",
)

ACTION_ITEM_TEMPLATES = (
    "Add an upper bound to the retry policy in the {service} client and alert on retry rate.",
    "Size the {service} connection pool from the replica count rather than a constant.",
    ("Cover the {service} circuit-breaker config with a test so a config-only change cannot "
    "disable it."),
    "Split the {service} backfill into batches that release the lock between chunks.",
    "Jitter the scheduled invalidation for {service} so the stampede cannot re-form.",
    "Alert on clock skew across the {service} fleet before it invalidates tokens.",
    "Pin the dependency's timeout explicitly in {service} instead of inheriting the default.",
    "Cap debug log volume on {service} and rotate before the volume fills.",
    "Add the missing index and a query-plan check to {service}'s migration review.",
    "Make the {service} health check probe its actual dependency.",
    "Propagate back-pressure from {service} to its callers rather than absorbing it.",
    "Hold {service} canaries for a full error-budget window before promotion.",
)

CONTRIBUTING_FACTORS = (
    ("The runbook's threshold was correct but the alert fired at a different number, so the first "
    "responder believed the graph rather than the procedure."),
    "The on-call had never run this procedure outside a drill, and the drill used a smaller fleet.",
    "The dashboard aggregated across regions, which hid that only one region was failing.",
    "The alert was paging but had been silenced during an earlier unrelated maintenance window.",
    "The dependency was marked degraded rather than critical, so no downstream owner was paged.",
)

INCIDENT_TITLES = (
    "Elevated error rate on {service}",
    "{service} latency regression after deploy",
    "Partial outage on {service} in {region}",
    "{service} unavailable for {minutes} minutes",
    "Degraded writes on {service}",
    "{service} queue backlog past paging threshold",
)

# ── Changelog ─────────────────────────────────────────────────────────────────────────
CHANGE_KINDS = ("deploy", "config", "migration", "infra", "flag")
CHANGE_SUMMARIES = {
    "deploy": (
        "release {version}: {detail}",
        "hotfix {version}: {detail}",
        "canary {version} promoted to full fleet",
    ),
    "config": (
        "set {key} to {value}",
        "raised {key} from {old} to {value}",
        "lowered {key} from {old} to {value}",
    ),
    "migration": (
        "schema migration {version}: {detail}",
        "backfill {version} over {rows} rows",
    ),
    "infra": (
        "replica count {old} -> {value}",
        "instance class change in {region}",
        "volume expanded to {value}Gi",
    ),
    "flag": (
        "flag {key} enabled at {value} percent",
        "flag {key} disabled after {detail}",
    ),
}
CHANGE_DETAILS = (
    "connection pool tuning",
    "retry budget added to the client",
    "circuit breaker default restored",
    "index added on the hot query path",
    "timeout pinned explicitly",
    "back-pressure propagated to callers",
    "health check repointed at the dependency",
    "debug logging removed",
    "cache prefix invalidation scoped",
    "consumer group rebalance fix",
)
CONFIG_KEYS = (
    "http.client.timeout_ms", "pool.max_connections", "retry.max_attempts",
    "breaker.error_threshold", "cache.ttl_seconds", "consumer.max_poll_records",
    "ingress.rps_limit", "gc.heap_mb",
)

# ── Alerts ────────────────────────────────────────────────────────────────────────────
ALERT_NAMES = ("HighLatencyP99", "ErrorRateSpike", "DiskPressure", "QueueBacklog",
               "PodCrashLoop", "CertExpiringSoon", "ReplicaLagHigh", "MemoryPressure")

# ── Threads ───────────────────────────────────────────────────────────────────────────
# Deliberately noisy: abbreviated service names from the alias table, lowercase, misspellings,
# and the answer stated once, in passing, in a reply. This is where BM25 loses and dense wins,
# and that asymmetry is the reason the hybrid ablation has different rows instead of three
# copies of one number.
THREAD_OPENERS = (
    "anyone else seeing {alias} throwing? dashboards look angry",
    "{alias} pageing again, third time this week",
    "quick one — whats the drain threshold on {alias}? cant find the runbok",
    "{alias} looks wedged, lag climbing since ~20m ago",
    "is {alias} in a maintenance window rn or is this real",
    "getting {sig} from {alias}, ring any bells",
)
THREAD_REPLIES = (
    "checking",
    "yeah i see it too",
    "not us, we didnt ship anything today",
    "hold on, looking at the graphs",
    "could be the upstream again",
    "someone silenced this earlier i think",
    "which region?",
    "i'll grab the runbook",
    "ack, taking it",
    "we saw this in the last one too",
)
THREAD_FACT_DROPS = (
    "iirc its {threshold} on {alias}, not the number on the dashbaord",
    "{threshold} is the paging line for {alias} — the graph is aggregated so it looks lower",
    "runbook says escalate to {escalate} past {threshold} on {alias}",
    "we hit this before, root cause was {cause}",
    "last time it was {cause} — check that first",
    "the {alias} one is {threshold}, the other services in that procedure are different",
)
THREAD_CLOSERS = (
    "ok back to normal",
    "resolved, writing it up",
    "leaving the alert firing until the backfill finishes",
    "filed a follow-up",
    "closing this out",
)
THREAD_AUTHORS = ("asha", "brendan", "chidi", "dana", "elif", "farid", "greta", "hyun",
                  "ines", "jonas", "kavya", "luis", "mira", "noor", "oskar", "priya")

# ── Change freezes (carried in the changelog store as notices) ─────────────────────────
# One frozen-with-exception team and one frozen-without team PER COHORT. The pair is the pivot of
# family 6: same shape, same window, one has an approved exception ticket and one does not. A pair
# whose halves sit in different cohorts is not a pair any single split can use.
FREEZE_REASONS = ("quarter close", "peak readiness", "regulatory audit window", "release train freeze")

# How many distinct documents may state one fact. Restatement across stores is what makes
# fact-level relevance necessary; UNBOUNDED restatement is what makes recall@20 free. Both halves
# of Part 3 are load-bearing and they pull in opposite directions, so the budget is explicit and
# reported (see `Corpus.duplication_stats`) rather than being whatever the generator happened to do.
#
# A restatement is only *written into the text* if the budget allows it — checked before the
# sentence is composed, never after. Writing the sentence and then declining to attach the fact
# would leave a passage that states the fact but is not in its gold set, which is a false negative
# manufactured by the generator itself: the worst possible label noise, because it is invisible
# and it penalises exactly the retriever that worked.
RESTATEMENT_BUDGET = {
    "threshold": 3,          # runbook + at most two of {postmortem, alert, thread}
    "root_cause": 2,         # the postmortem itself + at most one thread mentioning it
}


# ======================================================================================

@dataclass
class _Gen:
    """Mutable generation state. Threaded explicitly; nothing here is module-level."""

    rng: Random
    catalog: Catalog
    units: list[Unit] = field(default_factory=list)
    facts: dict[str, Fact] = field(default_factory=dict)
    docs: dict[str, dict] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def next_id(self, kind: str) -> int:
        self._counters[kind] = self._counters.get(kind, 0) + 1
        return self._counters[kind]

    def doc(self, store: str, doc_id: str, title: str, entity_ids: list[str], split: str) -> None:
        self.docs[doc_id] = {
            "doc_id": doc_id, "store": store, "title": title,
            "entity_ids": sorted(set(entity_ids)), "split": split,
        }

    def unit(
        self, doc_id: str, store: str, text: str, kind: str,
        heading_path: tuple[str, ...] = (), entity_ids: list[str] | None = None,
    ) -> Unit:
        n = self.next_id(f"u:{doc_id}")
        u = Unit(
            unit_id=f"{doc_id}#u{n}", doc_id=doc_id, store=store, text=text.strip(),
            kind=kind, heading_path=heading_path, entity_ids=sorted(set(entity_ids or ())),
        )
        self.units.append(u)
        return u

    def fact(
        self, fact_id: str, kind: str, subject: str, value: Any, units: list[Unit],
        *, valid_from: str | None = None, valid_to: str | None = None,
    ) -> Fact:
        """Record a fact and its provenance, at render time.

        Facts are additive across units: the same fact_id may be reinforced by a later store
        (a threshold stated in a runbook, restated in a postmortem, mentioned in a thread). That
        accumulation IS the reason relevance must be fact-level — see `relevant_passages`.
        """
        existing = self.facts.get(fact_id)
        if existing is None:
            split = self.catalog.split_of(subject) if subject in self.catalog.services else ""
            existing = Fact(
                fact_id=fact_id, kind=kind, subject=subject, value=value,
                valid_from=valid_from, valid_to=valid_to, split=split,
            )
            self.facts[fact_id] = existing
        for u in units:
            if u.unit_id not in existing.unit_ids:
                existing.unit_ids.append(u.unit_id)
        return existing

    def documents_carrying(self, fact_id: str) -> int:
        """How many distinct documents state a fact. The restatement budget is counted in these."""
        fact = self.facts.get(fact_id)
        if fact is None:
            return 0
        return len({u.split("#")[0] for u in fact.unit_ids})

    def restate(self, fact_id: str, unit: Unit, *, max_documents: int) -> bool:
        """Attach an existing fact to a new document, up to a cap. Returns whether it attached.

        The cap is the mirror-image check from Part 3: fact-level relevance is the fix for
        restatement, but a fact restated in twelve passages makes recall@20 trivially easy and the
        family stops discriminating between retrievers in the *other* direction. Two to four
        documents per fact is the band where retrieving any one of them is a genuine success and
        finding them all is still work.
        """
        if self.documents_carrying(fact_id) >= max_documents:
            return False
        fact = self.facts[fact_id]
        if unit.unit_id not in fact.unit_ids:
            fact.unit_ids.append(unit.unit_id)
        return True


def generate(seed: int, out_dir: str) -> Corpus:
    """Generate the corpus deterministically and write it, with the fact table, to `out_dir`.

    Determinism rules, inherited from X-World's `seed.py` and obeyed throughout this module:
      1. One `Random(seed)` instance, threaded explicitly. No module-level `random`.
      2. No iteration over sets. Lists and sorted() only.
      3. No `datetime.now()` anywhere — all time is arithmetic on FROZEN_NOW.
      4. Units appended in a fixed order, so unit ids (and therefore provenance) are stable.
    """
    rng = Random(seed)
    catalog = graph.build_catalog(rng)
    gen = _Gen(rng=rng, catalog=catalog)

    _gen_services(gen)
    procedures = _gen_runbooks(gen)
    _gen_policies(gen)
    incidents = _gen_postmortems(gen, procedures)
    _gen_changelog(gen, incidents)
    _gen_alerts(gen, procedures)
    _gen_threads(gen, procedures, incidents)

    _assert_generation_invariants(gen, procedures)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "units.jsonl", [_unit_row(u) for u in gen.units])
    _write_jsonl(out / "facts.jsonl", [_fact_row(f) for f in _sorted_facts(gen.facts)])
    _write_jsonl(out / "docs.jsonl", [gen.docs[d] for d in sorted(gen.docs)])
    (out / "services.json").write_text(
        json.dumps(
            {
                "generator_version": GENERATOR_VERSION,
                "frozen_now": FROZEN_NOW.isoformat(),
                "services": [asdict(catalog.services[s]) for s in catalog.ids()],
                "edges": [list(e) for e in catalog.edges],
                "aliases": {a: catalog.aliases[a] for a in sorted(catalog.aliases)},
            },
            indent=2, sort_keys=False,
        ) + "\n",
        encoding="utf-8",
    )
    (out / "meta.json").write_text(
        json.dumps(
            {
                "generator_version": GENERATOR_VERSION,
                "seed": seed,
                "frozen_now": FROZEN_NOW.isoformat(),
                "chunking": PROVISIONAL_CHUNKING,
                "procedures": [
                    {
                        "procedure_id": p["procedure_id"], "procedure_key": p["procedure_key"],
                        "slug": p["slug"], "split": p["split"],
                        "services": p["services"], "title": p["title"],
                    }
                    for p in procedures
                ],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return Corpus(str(out))


# ── services store ────────────────────────────────────────────────────────────────────
def _gen_services(gen: _Gen) -> None:
    """One catalog card per service: owner, tier, rotation, and its dependency edges.

    Facts emitted here (`owner`, `tier`, `dependency`) are what family 3 and family 6 cite, and
    the card is the only passage in the corpus that states a tier — which is exactly why family 3
    needs the graph rather than more retrieval depth: the tier of a service two hops away is in a
    different document from the dependency edge that reaches it.
    """
    cat = gen.catalog
    for sid in cat.ids():
        svc = cat.services[sid]
        doc_id = f"svc-{sid}"
        gen.doc("services", doc_id, f"Service catalog — {sid}", [sid], svc.split)
        head = (f"Service catalog — {sid}",)

        deps = cat.dependencies_of(sid)
        dependents = cat.dependents_of(sid)
        dep_line = ", ".join(f"{d} ({cat.criticality(sid, d)})" for d in deps) or "none"
        rdep_line = ", ".join(dependents) or "none"
        card = (
            f"## {sid}\n"
            f"- Owning team: **{svc.team}**\n"
            f"- Tier: **{svc.tier}**\n"
            f"- On-call rotation: `{svc.rotation}` ({svc.rotation_hours})\n"
            f"- Repository: `{svc.repo}`\n"
            f"- Depends on: {dep_line}\n"
            f"- Depended on by: {rdep_line}\n"
        )
        u_card = gen.unit(doc_id, "services", card, "card", head, [sid, *deps, *dependents])
        gen.fact(f"owner:{sid}", "owner", sid, svc.team, [u_card])
        gen.fact(f"tier:{sid}", "tier", sid, svc.tier, [u_card])
        gen.fact(f"rotation:{sid}", "rotation", sid, svc.rotation, [u_card])
        for d in deps:
            gen.fact(
                f"dependency:{sid}->{d}", "dependency", sid,
                {"depends_on": d, "criticality": cat.criticality(sid, d)}, [u_card],
            )


# ── runbooks store: the near-duplicate trap ───────────────────────────────────────────
def _gen_runbooks(gen: _Gen) -> list[dict]:
    """~120 procedural docs from 24 procedures, each fanned out over 3-5 cohort-local services.

    Sibling docs share their wording exactly and differ only in the slot values. Every slot value
    is drawn without replacement across the siblings, and `_assert_generation_invariants` proves
    it — if two siblings shared a threshold, the near-duplicate question would have two correct
    answers and the family would score as noise.
    """
    rng, cat = gen.rng, gen.catalog
    procedures: list[dict] = []

    # Procedure budget per cohort, proportional to cohort size. Every cohort gets procedures so
    # families 1 and 2 exist in train, dev and test alike.
    per_split = {"train": 17, "dev": 5, "test": 4}
    combos = [
        (arch, variant_label, variant_word)
        for arch in PROCEDURE_ARCHETYPES
        for variant_label, variant_word in SUBSYSTEM_VARIANTS
    ]

    combo_cursor = 0
    for split in graph.SPLITS:
        pool = cat.ids(split=split)
        for _ in range(per_split[split]):
            arch, variant_label, variant_word = combos[combo_cursor % len(combos)]
            combo_cursor += 1
            proc_no = gen.next_id("procedure")
            # The ordinal is part of the key, and it has to be. There are 26 procedures and 24
            # (archetype, variant) combinations, so `combos` wraps and two procedures — in
            # different cohorts — share a (slug, variant) pair. Keying facts on (slug, variant)
            # merged those two into a single near-duplicate group whose members straddled train and
            # test, which broke the cohort-local fanout guarantee *and* let family 2 ask a question
            # whose "siblings" were unrelated documents.
            proc_key = f"p{proc_no:03d}-{arch['slug']}-{variant_word}"
            procedure_id = f"proc-{proc_no:03d}-{arch['slug']}"

            # Fanout is capped by the number of distinct escalation targets the cohort can offer,
            # so `_distinct_escalations` can always return all-different answers. The test cohort
            # (two teams, four rotations) is the binding case.
            fanout = rng.randint(*NEAR_DUPLICATE_FANOUT)
            fanout = min(fanout, len(pool), len(cohort_rotations(cat, split)))
            # Prefer one service per team, so siblings are near-identical *documents* about
            # unrelated services rather than five documents about one team's stack.
            services = _spread_across_teams(rng, cat, pool, fanout)

            thresholds = rng.sample(THRESHOLD_POOL, fanout)
            batches = rng.sample(BATCH_POOL, fanout)
            waits = rng.sample(WAIT_POOL, fanout)
            escalations = _distinct_escalations(rng, cat, services, split)
            store_word = rng.choice(STORE_WORDS)
            region = rng.choice(REGIONS)
            secret = rng.choice(SECRET_PATHS)

            entries = []
            for i, sid in enumerate(services):
                slots = {
                    "service": sid,
                    "queue": f"{cat.services[sid].team}.{arch['slug'].replace('-', '_')}.{variant_word}",
                    "threshold": thresholds[i],
                    "batch": batches[i],
                    "wait": waits[i],
                    "escalate": escalations[i],
                    "store": store_word,
                    "region": region,
                    "secret": secret,
                    "version": f"v{2 + i}.{4 + proc_no % 7}.{i}",
                    "minutes": 10 + 5 * i,
                }
                title = arch["title"].format(**slots) + f" ({variant_label})"
                doc_id = f"rb-{proc_no:03d}-{sid}"
                gen.doc("runbooks", doc_id, title, [sid], split)
                head = (title,)

                intro = (
                    f"# {title}\n\n"
                    f"Applies to **{sid}** (tier {cat.services[sid].tier}, owned by "
                    f"{cat.services[sid].team}). Paging threshold for this service: "
                    f"**{slots['threshold']}**. Escalation target: `{slots['escalate']}`.\n\n"
                    f"> This procedure exists for several services with the same shape. The "
                    f"thresholds and escalation targets are **not** the same between them; read "
                    f"the one for the service you are working on."
                )
                u_intro = gen.unit(doc_id, "runbooks", intro, "section", head, [sid])
                step_units = [u_intro]
                # All steps share one heading path. Giving each step its own ("Step 4") would make
                # every step an unmergeable group, so structure-aware chunking would emit one
                # 40-token passage per step and the sweep's structure-aware row would be measuring
                # heading density rather than chunk size.
                step_head = head + ("Procedure",)
                for step_no, step_tmpl in enumerate(arch["steps"], start=1):
                    text = f"{step_no}. " + step_tmpl.format(**slots)
                    step_units.append(gen.unit(doc_id, "runbooks", text, "step", step_head, [sid]))

                esc_head = head + ("Escalation",)
                # The service is named here on purpose. When this section lands in its own
                # passage, a text that says only "escalate to `X-primary`" does not say which
                # service it is the escalation path *for* — so it is unretrievable for the
                # question it is the answer to, no matter how good the retriever is. The entity
                # linking check is what surfaced this, which is the argument for running it on the
                # generator's own output rather than only on a hand-labelled sample.
                esc_text = (
                    f"**Escalation for {sid}.** If this procedure does not resolve the symptom on "
                    f"{sid}, escalate to `{slots['escalate']}`. Do not silence a paging alert to "
                    f"buy time; the alerting policy treats that as an unresolved failure at review."
                )
                u_esc = gen.unit(doc_id, "runbooks", esc_text, "section", esc_head, [sid])

                # Facts. The threshold fact is family 2's whole question, so its provenance is
                # the intro unit AND the steps that repeat the number — restatement inside one
                # document, which is the cheapest case fact-level relevance has to handle.
                threshold_units = [u_intro] + [
                    u for u in step_units[1:] if str(slots["threshold"]) in u.text
                ]
                f_threshold = gen.fact(
                    f"threshold:{proc_key}:{sid}", "threshold", sid,
                    slots["threshold"], threshold_units,
                )
                f_escalate = gen.fact(
                    f"escalation:{proc_key}:{sid}", "escalation_target", sid,
                    slots["escalate"], [u_intro, u_esc],
                )
                f_procedure = gen.fact(
                    f"procedure:{proc_key}:{sid}", "procedure", sid,
                    {"slug": arch["slug"], "variant": variant_word, "title": title,
                     "procedure_key": proc_key},
                    step_units + [u_esc],
                )
                f_queue = gen.fact(
                    f"queue:{proc_key}:{sid}", "queue", sid, slots["queue"],
                    [u for u in step_units if slots["queue"] in u.text] or [u_intro],
                )
                entries.append({
                    "service": sid, "doc_id": doc_id, "title": title, "slots": slots,
                    "fact_threshold": f_threshold.fact_id, "fact_escalate": f_escalate.fact_id,
                    "fact_procedure": f_procedure.fact_id, "fact_queue": f_queue.fact_id,
                })

            procedures.append({
                "procedure_id": procedure_id, "procedure_key": proc_key, "slug": arch["slug"],
                "variant": variant_word, "variant_label": variant_label, "split": split,
                "services": services, "title": arch["title"], "entries": entries,
            })
    return procedures


def _spread_across_teams(rng: Random, cat: Catalog, pool: list[str], n: int) -> list[str]:
    """Pick `n` services from `pool`, at most one per team while that is possible."""
    by_team: dict[str, list[str]] = {}
    for sid in pool:
        by_team.setdefault(cat.services[sid].team, []).append(sid)
    teams = sorted(by_team)
    rng.shuffle(teams)
    picked: list[str] = []
    for team in teams:
        if len(picked) == n:
            break
        picked.append(rng.choice(sorted(by_team[team])))
    while len(picked) < n:
        candidate = rng.choice(pool)
        if candidate not in picked:
            picked.append(candidate)
    return sorted(picked)


def cohort_rotations(cat: Catalog, split: str) -> list[str]:
    """Every escalation rotation inside one cohort: `<team>-primary` and `<team>-secondary`.

    Two per team rather than one, because the test cohort has only two teams and family 2 needs
    at least three *distinct* escalation targets to fan a procedure out over. `Service.rotation`
    stays `<team>-primary` so the primary rotation names still match X-World's.
    """
    teams = sorted({cat.services[s].team for s in cat.ids(split=split)})
    return [f"{t}-{pos}" for t in teams for pos in ("primary", "secondary")]


def _distinct_escalations(rng: Random, cat: Catalog, services: list[str], split: str) -> list[str]:
    """One escalation rotation per sibling, all different, all inside the procedure's cohort.

    Two separate requirements, both load-bearing:

    - **All different.** Family 2 asks "which rotation does *this* service escalate to", and
      identical answers across siblings would let a retriever that returned the wrong sibling
      score as correct — the family would measure nothing.
    - **Cohort-local.** Sampling fleet-wide let a train-cohort runbook escalate to
      `shipping-primary`, a dev-cohort rotation. Nothing in the entity-disjointness test would
      catch it, because the leak is in the *answer string* rather than in the question's entity
      list, and a fine-tuned encoder trained on train questions would still be learning that
      dev rotation name.
    """
    rotations = cohort_rotations(cat, split)
    return rng.sample(rotations, len(services))


# ── policies store ────────────────────────────────────────────────────────────────────
def _gen_policies(gen: _Gen) -> None:
    """X-World's four policy documents, split into numbered clauses, one clause per unit.

    Read off disk and stored in the corpus rather than referenced, so the corpus hash covers
    them: a silently edited clause would otherwise invalidate every family-6 answer with no trace.
    Clause facts have no service subject, so they carry `split=""` and belong to every cohort —
    the policy is fleet-wide, which is why family 6 needs two documents to answer one question.
    """
    root = Path(__file__).with_name("policies")
    for path in sorted(root.glob("*.md")):
        doc_id = f"pol-{path.stem}"
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        gen.doc("policies", doc_id, title, [], "")
        head = (title,)
        for clause_no, clause in enumerate(_numbered_clauses(text), start=1):
            u = gen.unit(doc_id, "policies", clause, "clause", head + (f"Clause {clause_no}",))
            gen.fact(
                f"policy:{path.stem}:{clause_no}", "policy_clause", path.stem,
                {"document": path.stem, "clause": clause_no}, [u],
            )


def _numbered_clauses(text: str) -> list[str]:
    """Split a policy document on its numbered clauses, keeping each clause whole."""
    clauses: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        starts_clause = stripped[:2].rstrip(".").isdigit() and stripped[1:3] in (". ", ".", " ")
        if starts_clause and buf:
            clauses.append(" ".join(b.strip() for b in buf).strip())
            buf = []
        if stripped.startswith("#"):
            continue
        if stripped:
            buf.append(line)
    if buf:
        clauses.append(" ".join(b.strip() for b in buf).strip())
    return [c for c in clauses if c]


# ── postmortems store ─────────────────────────────────────────────────────────────────
def _gen_postmortems(gen: _Gen, procedures: list[dict]) -> list[dict]:
    """400 incident write-ups. Sections are units; root causes, action items and signatures are facts.

    Two design points that families 5 and 7 depend on:
      - Each (service, signature) pair recurs 2-4 times, so "have we seen this before" has a set
        answer rather than a single hit, and a retriever that stops at k=5 misses part of it.
      - The contributing-factors section RESTATES a runbook threshold for the same service. That
        restatement across stores is the reason `relevant_passages` must expand through the fact
        table; strict passage-ID grading would call retrieving the postmortem a miss when the
        runbook happened to be the labelled document.
    """
    rng, cat = gen.rng, gen.catalog
    thresholds_by_service = _thresholds_by_service(procedures)

    # Signature recurrence: build (service, signature) groups first, then render.
    plans: list[dict] = []
    services = cat.ids()
    per_service = STORE_TARGETS["postmortems"] // len(services)     # 6
    remainder = STORE_TARGETS["postmortems"] - per_service * len(services)
    for idx, sid in enumerate(services):
        count = per_service + (1 if idx < remainder else 0)
        # 2-3 signatures per service, each recurring, so causal_recall always has a set.
        sigs = rng.sample(SIGNATURES, 3)
        for j in range(count):
            plans.append({"service": sid, "signature": sigs[j % 3]})

    incidents: list[dict] = []
    for plan in plans:
        sid = plan["service"]
        svc = cat.services[sid]
        inc_no = gen.next_id("incident")
        incident_id = f"INC-{2000 + inc_no}"
        started = _iso_date(rng.randint(20, HISTORY_DAYS))
        region = rng.choice(REGIONS)
        minutes = rng.choice((8, 12, 17, 23, 31, 46, 58, 74))
        title = rng.choice(INCIDENT_TITLES).format(service=sid, region=region, minutes=minutes)
        cause = rng.choice(ROOT_CAUSES)
        severity = rng.choice((1, 2, 2, 3, 3))

        doc_id = f"pm-{incident_id}"
        # A postmortem may name a second service, but only ever one inside the same cohort:
        # a write-up spanning cohorts would put a test entity in a train question's gold set.
        others = [s for s in cat.ids(split=svc.split) if s != sid]
        second = rng.choice(others) if rng.random() < 0.35 and others else None
        entity_ids = [sid] + ([second] if second else [])
        gen.doc("postmortems", doc_id, f"{incident_id}: {title}", entity_ids, svc.split)
        head = (f"{incident_id}: {title}",)

        also = f" {second} was also affected as a downstream consumer." if second else ""
        summary = (
            f"# {incident_id}: {title}\n\n"
            f"**Severity:** {severity}  •  **Date:** {started}  •  **Region:** {region}  •  "
            f"**Duration:** {minutes} minutes  •  **Service:** {sid} (tier {svc.tier}, "
            f"{svc.team})\n\n"
            f"{sid} served elevated errors for {minutes} minutes. The failure surfaced as "
            f"{plan['signature']}.{also}"
        )
        u_summary = gen.unit(doc_id, "postmortems", summary, "section", head + ("Summary",),
                             entity_ids)

        detection = (
            f"## Detection\n"
            f"The first signal was {plan['signature']} in the {sid} logs, {rng.randint(2, 19)} "
            f"minutes before any alert fired. Detection came from "
            f"{rng.choice(('the paging alert', 'a customer report', 'a downstream owner noticing errors', 'the on-call reading a dashboard for an unrelated reason'))}, "
            f"which is {rng.choice(('the intended path', 'not the intended path and is an action item below'))}."
        )
        u_detection = gen.unit(doc_id, "postmortems", detection, "section",
                               head + ("Detection",), [sid])

        impact_pct = rng.choice((0.4, 1.2, 3.5, 7.0, 12.0, 22.0, 41.0))
        impact = (
            f"## Impact\n"
            f"Approximately **{impact_pct}%** of requests to {sid} failed or timed out for "
            f"{minutes} minutes in {region}. "
            f"{'Downstream ' + second + ' saw a smaller elevation over the same window. ' if second else ''}"
            f"The error budget for {sid} absorbed "
            f"{rng.choice(('a negligible fraction of', 'roughly a fifth of', 'most of', 'more than the remainder of'))} "
            f"the month's allowance."
        )
        u_impact = gen.unit(doc_id, "postmortems", impact, "section", head + ("Impact",),
                            entity_ids if second else [sid])

        t_ack = rng.randint(2, 7)
        t_runbook = max(t_ack + 2, minutes // 3)
        t_mitigated = max(t_runbook + 2, int(minutes * 0.8))
        timeline = (
            f"## Timeline (UTC)\n"
            f"- **T+0** — first {plan['signature']} in the {sid} logs; no alert yet.\n"
            f"- **T+{t_ack}** — paging alert fires; `{svc.rotation}` acknowledges.\n"
            f"- **T+{t_ack + 1}** — responder confirms the symptom is not isolated to one replica.\n"
            f"- **T+{t_runbook}** — responder opens the runbook for {sid} and begins the "
            f"documented procedure.\n"
            f"- **T+{t_runbook + 2}** — "
            f"{rng.choice(('the procedure does not clear the symptom and the responder escalates', 'the procedure begins to take effect', 'a second responder joins and takes the dependency side'))}.\n"
            f"- **T+{t_mitigated}** — mitigation applied; error rate begins falling.\n"
            f"- **T+{minutes}** — error rate returns to baseline; incident resolved."
        )
        u_timeline = gen.unit(doc_id, "postmortems", timeline, "section", head + ("Timeline",),
                              [sid])

        rc = (
            f"## Root cause\n"
            f"The root cause was that {cause}. The signature {plan['signature']} is a symptom of "
            f"that condition and not the condition itself, which is why restarting {sid} shortened "
            f"the incident without preventing the recurrence."
        )
        u_rc = gen.unit(doc_id, "postmortems", rc, "section", head + ("Root cause",), [sid])

        # Contributing factors: restate a runbook threshold for this service, in different words.
        # The budget is checked BEFORE the sentence is written — see RESTATEMENT_BUDGET.
        restated_fact_id = None
        factor = rng.choice(CONTRIBUTING_FACTORS)
        threshold_choices = thresholds_by_service.get(sid, [])
        if threshold_choices and rng.random() < 0.55:
            pick = rng.choice(threshold_choices)
            if gen.documents_carrying(pick["fact_id"]) < RESTATEMENT_BUDGET["threshold"]:
                restated_fact_id = pick["fact_id"]
                factor += (
                    f" For the record, the paging line for this procedure on {sid} is "
                    f"{pick['value']} — the value in the runbook is correct and the dashboard's "
                    f"aggregate reading was not."
                )
        # Named, for the third time in this file, because the section stands alone as a passage:
        # a "contributing factors" chunk that mentions neither the incident nor the service is
        # unretrievable for the question it answers. The entity-linking check caught all three.
        cf = f"## Contributing factors\nOn {sid} during {incident_id}: {factor}"
        u_cf = gen.unit(doc_id, "postmortems", cf, "section", head + ("Contributing factors",),
                        [sid])

        # Action items — ONE UNIT EACH, because family 7's answer enumerates their ids and a
        # single section holding all of them would make the family winnable at k=2. See
        # ATOMIC_UNIT_KINDS.
        n_items = rng.randint(1, 4)
        item_rows = []
        item_units: dict[str, Unit] = {}
        for _ in range(n_items):
            ai_no = gen.next_id("action_item")
            ai_id = f"AI-{5000 + ai_no}"
            status = rng.choice(("open", "open", "closed"))
            text = rng.choice(ACTION_ITEM_TEMPLATES).format(service=sid)
            # Each item names its incident and its service, because as a standalone passage it has
            # no surrounding section to inherit that context from.
            item_units[ai_id] = gen.unit(
                doc_id, "postmortems",
                f"- **{ai_id}** [{status}] ({incident_id}, {sid}) {text}",
                "item", head + ("Action items",), [sid],
            )
            item_rows.append({"id": ai_id, "status": status, "text": text})

        gen.fact(f"root_cause:{incident_id}", "root_cause", sid,
                 {"incident_id": incident_id, "cause": cause, "signature": plan["signature"]},
                 [u_summary, u_rc], valid_from=started)
        gen.fact(f"signature:{incident_id}", "signature", sid,
                 {"incident_id": incident_id, "signature": plan["signature"]},
                 [u_summary, u_timeline, u_detection], valid_from=started)
        gen.fact(f"impact:{incident_id}", "impact", sid,
                 {"incident_id": incident_id, "error_pct": impact_pct, "minutes": minutes,
                  "region": region},
                 [u_impact], valid_from=started)
        for row in item_rows:
            gen.fact(f"action_item:{row['id']}", "action_item", sid,
                     {"action_item_id": row["id"], "status": row["status"],
                      "incident_id": incident_id, "text": row["text"]},
                     [item_units[row["id"]]], valid_from=started)
        if restated_fact_id:
            # Same fact_id as the runbook's — this is the restatement, and it is why the gold
            # passage set for a threshold question spans two stores.
            gen.facts[restated_fact_id].unit_ids.append(u_cf.unit_id)

        incidents.append({
            "incident_id": incident_id, "service": sid, "second": second, "doc_id": doc_id,
            "date": started, "severity": severity, "signature": plan["signature"],
            "cause": cause, "action_items": item_rows, "split": svc.split, "title": title,
        })
    return incidents


def _thresholds_by_service(procedures: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for proc in procedures:
        for entry in proc["entries"]:
            out.setdefault(entry["service"], []).append({
                "fact_id": entry["fact_threshold"],
                "value": entry["slots"]["threshold"],
                "escalate": entry["slots"]["escalate"],
                "slug": proc["slug"],
                "title": entry["title"],
            })
    return out


# ── changelog store ───────────────────────────────────────────────────────────────────
def _gen_changelog(gen: _Gen, incidents: list[dict]) -> None:
    """3000 timestamped change entries, plus the freeze notices family 6 needs.

    One entry per unit, grouped into passages by service and time — a passage of six consecutive
    changes to one service is coherent; six changes to six services interleaved by timestamp is
    not, and it would make every temporal question retrieve the same soup.

    Vector search cannot do dates, which is the entire point of family 4: the question names two
    dates and the answer is whichever entries fall between them.
    """
    rng, cat = gen.rng, gen.catalog
    services = cat.ids()
    per_service = STORE_TARGETS["changelog"] // len(services)     # 50
    incidents_by_service: dict[str, list[dict]] = {}
    for inc in incidents:
        incidents_by_service.setdefault(inc["service"], []).append(inc)

    for sid in services:
        svc = cat.services[sid]
        doc_id = f"chg-{sid}"
        gen.doc("changelog", doc_id, f"Change log — {sid}", [sid], svc.split)
        head = (f"Change log — {sid}",)
        # Evenly spaced with jitter, so a two-incident window contains a handful of changes
        # rather than none or all of them.
        step = HISTORY_DAYS / per_service
        linked = incidents_by_service.get(sid, [])
        for i in range(per_service):
            days_ago = HISTORY_DAYS - int(i * step) - rng.randint(0, max(1, int(step) - 1))
            when = _iso_date(max(0, days_ago))
            kind = rng.choice(CHANGE_KINDS)
            chg_no = gen.next_id("change")
            change_id = f"CHG-{10000 + chg_no}"
            slots = {
                "version": f"v{1 + i // 12}.{i % 12}.{rng.randrange(0, 6)}",
                "detail": rng.choice(CHANGE_DETAILS),
                "key": rng.choice(CONFIG_KEYS),
                "value": rng.choice((2, 4, 8, 15, 30, 50, 100, 250, 500, 1000)),
                "old": rng.choice((1, 2, 3, 5, 10, 20, 60, 120)),
                "rows": rng.choice((120_000, 1_400_000, 9_100_000, 22_000_000)),
                "region": rng.choice(REGIONS),
            }
            summary = rng.choice(CHANGE_SUMMARIES[kind]).format(**slots)
            link = ""
            if linked and rng.random() < 0.18:
                inc = rng.choice(linked)
                link = f" (linked to {inc['incident_id']})"
            text = f"- `{when}` **{change_id}** [{kind}] {sid}: {summary}{link}"
            u = gen.unit(doc_id, "changelog", text, "entry", head, [sid])
            gen.fact(
                f"change:{change_id}", "change", sid,
                {"change_id": change_id, "kind": kind, "summary": summary, "date": when},
                [u], valid_from=when,
            )

    _gen_freeze_notices(gen)


def _gen_freeze_notices(gen: _Gen) -> None:
    """Two freeze notices per team: one active, one expired. Exceptions alternate.

    Family 6 — "can we deploy X during the freeze" — is answerable only by reading the freeze
    notice AND change-management clause 2, which live in different stores. A single-document
    retriever gets one of the two and answers confidently in one of the two directions.

    Four flavours, and the third and fourth are what make the family more than a lookup:

      active + approved exception   -> yes, citing the ticket
      active + no exception         -> no, citing the freeze
      expired + no exception        -> yes, and the *reason* is the date, not the ticket
      expired + approved exception  -> yes, but a retriever that matched on "EXC-" got it right
                                       for the wrong reason

    The expired flavours also do the arithmetic work: retrieving the correct freeze notice is not
    sufficient, because the notice for an expired freeze looks identical to an active one apart
    from two dates. That is the same reason family 4 exists, arriving through the policy families.

    Two windows per team rather than two teams per cohort, because the test cohort has only two
    teams and family 6 would have ten instances in it — a per-family number computed over ten
    questions is not a measurable number.
    """
    rng, cat = gen.rng, gen.catalog
    windows = {
        "active":  (_iso_date(2), _iso_date(-3)),      # started 2 days ago, ends in 3
        "expired": (_iso_date(48), _iso_date(41)),     # closed over a month ago
    }
    for split in graph.SPLITS:
        teams = sorted({cat.services[s].team for s in cat.ids(split=split)})
        for team_idx, team in enumerate(teams):
            team_services = sorted(s for s in cat.ids(split=split)
                                   if cat.services[s].team == team)
            # The exception alternates by TEAM, so both of a team's windows share it and all four
            # flavours occur. Alternating per (team, state) instead made the parity line up exactly
            # with the state — every active freeze had a ticket and every expired one did not — so
            # "active, no exception, refused" never occurred and family 6's answer was True for
            # every single question. A family with one class in it is not a measurable family, and
            # nothing about the retrieval numbers would have looked wrong.
            has_exception = team_idx % 2 == 0
            for state in ("active", "expired"):
                frm, to = windows[state]
                ticket = f"EXC-{4400 + gen.next_id('exc')}" if has_exception else None
                reason = rng.choice(FREEZE_REASONS)
                freeze_id = f"{team}-{state}"
                doc_id = f"frz-{freeze_id}"
                gen.doc("changelog", doc_id, f"Change freeze notice — team {team} ({state})",
                        team_services, split)
                head = (f"Change freeze notice — team {team} ({state})",)
                approved = (f"An approved exception exists: **{ticket}**."
                            if ticket else
                            "**No exception ticket has been approved for this freeze.**")
                text = (
                    f"## Change freeze — team {team}\n"
                    f"- Scope: `team:{team}` (all of {', '.join(team_services)})\n"
                    f"- Window: `{frm}` to `{to}`\n"
                    f"- Reason: {reason}\n"
                    f"- {approved}\n\n"
                    f"Deployments inside this window are governed by the change-management "
                    f"policy. The scope is the team, not an individual service."
                )
                u = gen.unit(doc_id, "changelog", text, "section", head, team_services)
                gen.fact(
                    f"freeze:{freeze_id}", "freeze", team_services[0],
                    {"freeze_id": freeze_id, "team": team, "scope": f"team:{team}",
                     "from": frm, "to": to, "state": state, "reason": reason,
                     "exception_ticket": ticket, "services": team_services},
                    [u], valid_from=frm, valid_to=to,
                )


# ── alerts store ──────────────────────────────────────────────────────────────────────
def _gen_alerts(gen: _Gen, procedures: list[dict]) -> None:
    """200 alert definitions with firing history, tying symptoms to services.

    Where an alert covers a procedure that has a paging threshold, the alert expression restates
    that threshold — a third store carrying the same fact, and the reason the fact-level gold set
    for a family-2 question is usually three passages wide rather than one.
    """
    rng, cat = gen.rng, gen.catalog
    thresholds_by_service = _thresholds_by_service(procedures)
    services = cat.ids()
    for i in range(STORE_TARGETS["alerts"]):
        sid = services[i % len(services)]
        svc = cat.services[sid]
        alert_no = gen.next_id("alert")
        name = ALERT_NAMES[i % len(ALERT_NAMES)]
        alert_id = f"ALT-{700 + alert_no}"
        severity = rng.choice((1, 2, 2, 3))
        paging = severity <= 2
        doc_id = f"alt-{sid}"
        if doc_id not in gen.docs:
            gen.doc("alerts", doc_id, f"Alert definitions — {sid}", [sid], svc.split)
        head = (f"Alert definitions — {sid}",)

        picks = thresholds_by_service.get(sid, [])
        pick = rng.choice(picks) if picks else None
        if pick and gen.documents_carrying(pick["fact_id"]) >= RESTATEMENT_BUDGET["threshold"]:
            # Budget spent. Drop the pick entirely rather than printing its value without linking
            # the fact — a passage that states a fact it is not labelled with is a generator-made
            # false negative, and it punishes the retriever that found the right passage.
            pick = None
        expr_value = pick["value"] if pick else rng.choice(
            [v for v in THRESHOLD_POOL if not picks or v not in {p["value"] for p in picks}]
            or list(THRESHOLD_POOL)
        )
        fires = rng.randint(0, 6)
        last_fired = _iso_date(rng.randint(1, 90)) if fires else "never"
        text = (
            f"### {alert_id} — {name} on {sid}\n"
            f"- Severity: **{severity}** ({'paging' if paging else 'non-paging'})\n"
            f"- Expression: `{name.lower()}{{service=\"{sid}\"}} > {expr_value}`\n"
            f"- Owning rotation: `{svc.rotation}`\n"
            f"- Fired {fires} times in the last 90 days; last fired {last_fired}.\n"
            + (f"- Runbook: {pick['title']}\n" if pick else "")
        )
        u = gen.unit(doc_id, "alerts", text, "entry", head, [sid])
        gen.fact(
            f"alert_binding:{alert_id}", "alert_binding", sid,
            {"alert_id": alert_id, "name": name, "severity": severity, "paging": paging},
            [u],
        )
        if pick:
            gen.restate(pick["fact_id"], u, max_documents=RESTATEMENT_BUDGET["threshold"])


# ── threads store: where BM25 loses ───────────────────────────────────────────────────
def _gen_threads(gen: _Gen, procedures: list[dict], incidents: list[dict]) -> None:
    """600 noisy incident-channel transcripts.

    Every design choice here is adversarial to BM25 and friendly to a fine-tuned dense encoder:
    abbreviated service names drawn from the alias table, lowercase, real misspellings
    ("runbok", "dashbaord", "pageing"), and the load-bearing fact stated once, in passing, in a
    reply, in different words from the runbook that states it canonically.

    That asymmetry between stores is what makes the hybrid ablation produce different rows
    instead of three copies of the same number.
    """
    rng, cat = gen.rng, gen.catalog
    thresholds_by_service = _thresholds_by_service(procedures)
    incidents_by_service: dict[str, list[dict]] = {}
    for inc in incidents:
        incidents_by_service.setdefault(inc["service"], []).append(inc)

    services = cat.ids()
    for i in range(STORE_TARGETS["threads"]):
        sid = services[i % len(services)]
        svc = cat.services[sid]
        thread_no = gen.next_id("thread")
        doc_id = f"thr-{thread_no:04d}-{sid}"
        alias = rng.choice(_aliases_for(cat, sid))
        when = _iso_date(rng.randint(1, HISTORY_DAYS))
        gen.doc("threads", doc_id, f"#incident-{sid} — {when}", [sid], svc.split)
        head = (f"#incident-{sid}",)

        picks = thresholds_by_service.get(sid, [])
        incs = incidents_by_service.get(sid, [])
        sig = rng.choice(SIGNATURES)
        authors = rng.sample(THREAD_AUTHORS, 4)

        msgs: list[tuple[str, str]] = [
            (authors[0], rng.choice(THREAD_OPENERS).format(alias=alias, sig=sig)),
        ]
        for _ in range(rng.randint(2, 5)):
            msgs.append((rng.choice(authors), rng.choice(THREAD_REPLIES)))

        # The fact drop: one message that carries a real fact, in passing, in different words.
        # Its index is recorded rather than recovered by matching the text later — a text match
        # would silently attach provenance to the wrong message the moment a template changed.
        # Budget checked before the message is composed, for the same reason as the postmortem
        # restatement: a thread that states a threshold it is not labelled with would be a
        # generator-manufactured false negative.
        dropped_fact_id = None
        drop_index = -1
        affordable = [
            p for p in picks
            if gen.documents_carrying(p["fact_id"]) < RESTATEMENT_BUDGET["threshold"]
        ]
        affordable_incs = [
            inc for inc in incs
            if gen.documents_carrying(f"root_cause:{inc['incident_id']}")
            < RESTATEMENT_BUDGET["root_cause"]
        ]
        if affordable and rng.random() < 0.5:
            pick = rng.choice(affordable)
            drop = rng.choice([t for t in THREAD_FACT_DROPS if "{threshold}" in t])
            drop_index = len(msgs)
            msgs.append((rng.choice(authors), drop.format(
                alias=alias, threshold=pick["value"], escalate=pick["escalate"], cause="")))
            dropped_fact_id = pick["fact_id"]
        elif affordable_incs:
            inc = rng.choice(affordable_incs)
            drop = rng.choice([t for t in THREAD_FACT_DROPS if "{cause}" in t])
            drop_index = len(msgs)
            msgs.append((rng.choice(authors), drop.format(
                alias=alias, cause=inc["cause"], threshold="", escalate="")))
            dropped_fact_id = f"root_cause:{inc['incident_id']}"

        for _ in range(rng.randint(0, 2)):
            msgs.append((rng.choice(authors), rng.choice(THREAD_REPLIES)))
        msgs.append((rng.choice(authors), rng.choice(THREAD_CLOSERS)))

        drop_unit = None
        for m_idx, (author, body) in enumerate(msgs):
            stamp = f"{9 + m_idx // 4:02d}:{(m_idx * 7) % 60:02d}"
            u = gen.unit(doc_id, "threads", f"**{author}** {stamp} — {body}", "message", head, [sid])
            if m_idx == drop_index:
                drop_unit = u
        if dropped_fact_id and drop_unit is not None:
            budget = RESTATEMENT_BUDGET[
                "root_cause" if dropped_fact_id.startswith("root_cause:") else "threshold"
            ]
            gen.restate(dropped_fact_id, drop_unit, max_documents=budget)


def _aliases_for(cat: Catalog, service_id: str) -> list[str]:
    return sorted(a for a, sid in cat.aliases.items() if sid == service_id)


# ── invariants ────────────────────────────────────────────────────────────────────────
def _assert_generation_invariants(gen: _Gen, procedures: list[dict]) -> None:
    """Properties the corpus must have for the benchmark to mean anything.

    These run inside `generate` rather than in the test suite because a corpus that violates one
    of them is not a failing test — it is a benchmark that reports plausible numbers about
    nothing. The near-duplicate assertion in particular is the difference between family 2
    measuring disambiguation and family 2 measuring coin flips.
    """
    # 1. Sibling runbooks must disagree on every discriminating value.
    for proc in procedures:
        for slot in ("threshold", "escalate"):
            values = [e["slots"][slot] for e in proc["entries"]]
            if len(set(values)) != len(values):
                raise AssertionError(
                    f"{proc['procedure_id']}: near-duplicate siblings share {slot}={values}; "
                    "the disambiguation question would have two correct answers"
                )
        if len(proc["services"]) < NEAR_DUPLICATE_FANOUT[0]:
            raise AssertionError(f"{proc['procedure_id']}: fanout {len(proc['services'])} < 3")

    # 2. Every fact has provenance. A fact with no unit is a gold label pointing at nothing, and
    #    it silently drags every recall number for its family toward zero.
    orphans = [f.fact_id for f in gen.facts.values() if not f.unit_ids]
    if orphans:
        raise AssertionError(f"{len(orphans)} facts have no provenance: {orphans[:5]}")

    # 3. Unit ids are unique, or provenance aliases two pieces of text.
    ids = [u.unit_id for u in gen.units]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate unit ids")

    # 4. A procedure's fanout must stay inside one cohort (see FANOUT_WITHIN_COHORT).
    if FANOUT_WITHIN_COHORT:
        for proc in procedures:
            splits = {gen.catalog.split_of(s) for s in proc["services"]}
            if len(splits) > 1:
                raise AssertionError(f"{proc['procedure_id']} fans out across cohorts {splits}")

    # 5. Restatement must actually happen, or fact-level relevance has nothing to do and the
    #    Part 3 attack cannot show a gap. At least 25% of threshold facts must be multi-unit.
    thresholds = [f for f in gen.facts.values() if f.kind == "threshold"]
    multi = [f for f in thresholds if len({u.split("#")[0] for u in f.unit_ids}) > 1]
    if thresholds and len(multi) / len(thresholds) < 0.25:
        raise AssertionError(
            f"only {len(multi)}/{len(thresholds)} threshold facts are restated across documents; "
            "fact-level relevance would be indistinguishable from passage-level"
        )


# ── serialization helpers ─────────────────────────────────────────────────────────────
def _iso_date(days_ago: int) -> str:
    return (FROZEN_NOW - timedelta(days=days_ago)).isoformat()


def _sorted_facts(facts: dict[str, Fact]) -> list[Fact]:
    return [facts[k] for k in sorted(facts)]


def _unit_row(u: Unit) -> dict:
    return {
        "unit_id": u.unit_id, "doc_id": u.doc_id, "store": u.store, "kind": u.kind,
        "heading_path": list(u.heading_path), "entity_ids": u.entity_ids, "text": u.text,
    }


def _fact_row(f: Fact) -> dict:
    return {
        "fact_id": f.fact_id, "kind": f.kind, "subject": f.subject, "value": f.value,
        "unit_ids": f.unit_ids, "valid_from": f.valid_from, "valid_to": f.valid_to,
        "split": f.split,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ======================================================================================

class Corpus:
    """Loaded corpus: passages, the fact table, and the relevance function over both."""

    def __init__(self, path: str, chunking: dict | None = None):
        self.path = Path(path)
        self.chunking = dict(chunking or PROVISIONAL_CHUNKING)
        self.passages: dict[str, Passage] = {}
        self.facts: dict[str, Fact] = {}
        self.units: dict[str, Unit] = {}

        meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        self.generator_version: str = meta["generator_version"]
        self.seed: int = meta["seed"]
        self.frozen_now: str = meta["frozen_now"]
        self.procedures: list[dict] = meta["procedures"]

        cat_raw = json.loads((self.path / "services.json").read_text(encoding="utf-8"))
        self.catalog = Catalog(
            services={s["service_id"]: Service(**s) for s in cat_raw["services"]},
            edges=tuple(tuple(e) for e in cat_raw["edges"]),
            aliases=dict(cat_raw["aliases"]),
        )

        self.docs = {row["doc_id"]: row for row in _read_jsonl(self.path / "docs.jsonl")}

        doc_units: dict[str, list[Unit]] = {}
        for row in _read_jsonl(self.path / "units.jsonl"):
            u = Unit(
                unit_id=row["unit_id"], doc_id=row["doc_id"], store=row["store"],
                text=row["text"], kind=row["kind"],
                heading_path=tuple(row["heading_path"]), entity_ids=row["entity_ids"],
            )
            self.units[u.unit_id] = u
            doc_units.setdefault(u.doc_id, []).append(u)

        for row in _read_jsonl(self.path / "facts.jsonl"):
            self.facts[row["fact_id"]] = Fact(
                fact_id=row["fact_id"], kind=row["kind"], subject=row["subject"],
                value=row["value"], unit_ids=list(row["unit_ids"]),
                valid_from=row["valid_from"], valid_to=row["valid_to"], split=row["split"],
            )

        self._chunk(doc_units)
        self._project_provenance()

    # ── chunking + provenance projection ──────────────────────────────────────────────
    def _chunk(self, doc_units: dict[str, list[Unit]]) -> None:
        cfg = {k: v for k, v in self.chunking.items() if k in ("size", "overlap", "structure_aware")}
        cfg.setdefault("size", 512)
        cfg.setdefault("overlap", 0.0)
        cfg.setdefault("structure_aware", False)
        self.unit_to_passages: dict[str, list[str]] = {}
        for doc_id in sorted(doc_units):
            for p in chunk_units(doc_units[doc_id], **cfg):
                p.entity_ids = graph.link_entities(p.text, self.catalog)
                self.passages[p.passage_id] = p
                for unit_id in p.unit_ids:
                    self.unit_to_passages.setdefault(unit_id, []).append(p.passage_id)

    def _project_provenance(self) -> None:
        """Populate `Fact.passage_ids` from `Fact.unit_ids` under the active chunking.

        This is the only place passage-level provenance is written, and it is derived every load.
        Nothing frozen to disk, so the Part 2 chunking sweep re-projects instead of invalidating
        the labels it is being scored with.
        """
        for fact in self.facts.values():
            seen: list[str] = []
            for unit_id in fact.unit_ids:
                for pid in self.unit_to_passages.get(unit_id, ()):
                    if pid not in seen:
                        seen.append(pid)
            fact.passage_ids = sorted(seen)

    # ── hashing ───────────────────────────────────────────────────────────────────────
    def hash(self) -> str:
        """Stable hash of the generated content: catalog + units + fact table.

        Passages are deliberately NOT hashed here. A passage id is a function of the chunking
        config, so hashing them would make the corpus identity change every time the Part 2 sweep
        tried a different chunk size — and the whole purpose of this hash is to detect the corpus
        drifting *under* results that were computed against it. `chunking_hash()` covers the other
        half, and `results/corpus_hash.json` records both side by side.

        Pitfall 18: a generator that drifts after labels are frozen invalidates everything
        silently. The hash is how you find out.
        """
        h = hashlib.sha256()
        h.update(f"{GENERATOR_VERSION}|{self.frozen_now}\n".encode())
        for sid in self.catalog.ids():
            svc = self.catalog.services[sid]
            h.update(f"{sid}|{svc.team}|{svc.tier}|{svc.split}|{svc.rotation}\n".encode())
        for edge in self.catalog.edges:
            h.update(("|".join(edge) + "\n").encode())
        for unit_id in sorted(self.units):
            u = self.units[unit_id]
            h.update(f"{unit_id}|{u.store}|{u.kind}|{'/'.join(u.heading_path)}\n".encode())
            h.update(u.text.encode("utf-8"))
            h.update(b"\n")
        for fact_id in sorted(self.facts):
            f = self.facts[fact_id]
            h.update(f"{fact_id}|{f.kind}|{f.subject}|{f.valid_from}|{f.valid_to}\n".encode())
            h.update(json.dumps(f.value, sort_keys=True).encode())
            h.update(("|".join(f.unit_ids) + "\n").encode())
        return h.hexdigest()

    def chunking_hash(self) -> str:
        """Hash of the passage layout: which units landed in which passage, in order."""
        h = hashlib.sha256()
        h.update(json.dumps(self.chunking, sort_keys=True).encode())
        for pid in sorted(self.passages):
            p = self.passages[pid]
            h.update(f"{pid}|{p.store}|{'|'.join(p.unit_ids)}\n".encode())
        return h.hexdigest()

    # ---------------------------------------------------------------------------------
    # THE relevance function. Everything else in the project calls this one.
    # ---------------------------------------------------------------------------------

    def relevant_passages(self, question) -> set[str]:
        """Gold passage set for a question, expanded through the fact table at call time.

            {p for f in question.gold_facts for p in self.facts[f].passage_ids}

        Fact-level, never passage-level. The corpus deliberately restates the same fact across
        stores — a queue threshold appears in the runbook, in the postmortem that discovered it,
        and in a thread mentioning it in passing. Strict passage-ID scoring calls a retrieval of
        the postmortem a miss when the runbook was the labelled one. It is not a miss; it is the
        right information in a different document.

        This is the highest-cost silent error in the project (pitfall 2): restatement is uneven
        across families, so the noise is *correlated with the thing being measured* — it eats the
        fine-tuning delta and eats it unevenly.

        Never freeze the returned set to disk. Expand at eval time, every time.
        """
        return {
            p
            for fact_id in question.gold_facts
            for p in self.facts[fact_id].passage_ids
        }

    def fact_coverage(self, passage_id: str, question) -> int:
        """How many of the question's gold facts this passage carries.

        Graded relevance comes free: a passage covering 3 of 4 gold facts is more relevant than
        one covering 1. This is the nDCG gain term (metrics.py) — graded, not binary, because
        the labels are already there and graded nDCG is what a search engineer expects to see.
        """
        return sum(
            1 for fact_id in question.gold_facts
            if passage_id in self.facts[fact_id].passage_ids
        )

    def gains(self, question) -> dict[str, int]:
        """`{passage_id: fact_coverage}` over the gold set — the gain vector nDCG consumes."""
        return {p: self.fact_coverage(p, question) for p in self.relevant_passages(question)}

    # ── reporting ─────────────────────────────────────────────────────────────────────
    def duplication_stats(self, questions: list | None = None) -> dict:
        """Passages-per-fact distribution, per kind and (optionally) per family.

        The mirror image of pitfall 2: a fact restated in twelve passages makes recall@20
        trivially easy. If a family's facts are heavily duplicated, either report it or thin
        the restatement — same corpus-too-easy check, one level down.
        """
        def summarise(counts: list[int]) -> dict:
            if not counts:
                return {"facts": 0}
            ordered = sorted(counts)
            return {
                "facts": len(ordered),
                "min": ordered[0],
                "median": ordered[len(ordered) // 2],
                "max": ordered[-1],
                "mean": round(sum(ordered) / len(ordered), 2),
                "multi_passage_pct": round(
                    100 * sum(1 for c in ordered if c > 1) / len(ordered), 1
                ),
                "histogram": {
                    str(n): sum(1 for c in ordered if c == n) for n in sorted(set(ordered))
                },
            }

        by_kind: dict[str, list[int]] = {}
        for fact in self.facts.values():
            by_kind.setdefault(fact.kind, []).append(len(fact.passage_ids))
        out = {
            "overall": summarise([len(f.passage_ids) for f in self.facts.values()]),
            "by_fact_kind": {k: summarise(v) for k, v in sorted(by_kind.items())},
        }
        if questions:
            by_family: dict[str, list[int]] = {}
            gold_sizes: dict[str, list[int]] = {}
            for q in questions:
                by_family.setdefault(q.family, []).extend(
                    len(self.facts[f].passage_ids) for f in q.gold_facts
                )
                gold_sizes.setdefault(q.family, []).append(len(self.relevant_passages(q)))
            out["by_family"] = {k: summarise(v) for k, v in sorted(by_family.items())}
            out["gold_set_size_by_family"] = {
                k: summarise(v) for k, v in sorted(gold_sizes.items())
            }
        return out

    def store_stats(self) -> dict:
        """Passage and unit counts per store, plus the chunk-length distribution.

        The passage count is a property of the *chunking*, not of the corpus, which is why it is
        reported next to the chunking config and never quoted on its own.
        """
        units: dict[str, int] = {}
        passages: dict[str, int] = {}
        lengths: list[int] = []
        for u in self.units.values():
            units[u.store] = units.get(u.store, 0) + 1
        for p in self.passages.values():
            passages[p.store] = passages.get(p.store, 0) + 1
            lengths.append(len(p.text))
        ordered = sorted(lengths)
        return {
            "chunking": self.chunking,
            "units_total": len(self.units),
            "passages_total": len(self.passages),
            "docs_total": len(self.docs),
            "facts_total": len(self.facts),
            "units_by_store": dict(sorted(units.items())),
            "passages_by_store": dict(sorted(passages.items())),
            "passage_chars": {
                "min": ordered[0] if ordered else 0,
                "p50": ordered[len(ordered) // 2] if ordered else 0,
                "p95": ordered[int(len(ordered) * 0.95)] if ordered else 0,
                "max": ordered[-1] if ordered else 0,
                "approx_tokens_p95": (ordered[int(len(ordered) * 0.95)] // CHARS_PER_TOKEN)
                if ordered else 0,
            },
        }
