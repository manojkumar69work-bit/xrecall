"""One OpenAI-compatible chat client, ported from X-World's `distill/models.py`.

Part 6 needs a frontier model to rank passages and Part 9's answerer will need one to write
prose. Both want the same three things from a client — a completion, what it cost, and a clear
line between "this call failed" and "stop the run" — so the client is shared rather than written
twice with two different retry policies.

WHAT WAS DROPPED FROM THE X-WORLD VERSION, AND WHY

X-World's client carries tool-calling: `tool_choice`, `ToolUseFailed`, per-call ids echoed back
into history. None of that applies here. A listwise judgment is one turn of prose in and one
ordering out, so the tool machinery would be dead code that still had to be read and trusted.
What was kept is the part that took the bruises: the retry classifier.

WHY `urllib` AND NOT THE `openai` SDK

The whole surface is one POST, and the retry policy is specific enough that an SDK's default
would be wrong in both directions — see `exhausted_quota`. Importing `distill` also stays free of
a dependency, which matters because `tests/` imports it to assert the classifier without a key.

THE RETRY POLICY IS THE POINT

Three failure classes arrive as HTTP status codes and want three different answers:

  - **Retriable** (408, 429-burst, 5xx, timeouts, transport): back off and try again.
  - **This request is wrong** (400, and other 4xx): raise now. Retrying a schema the provider
    rejects turns a clear error into a slow one.
  - **The account or the model is wrong** (401, 402, 403, 404, 429-daily): raise
    `FatalProviderError` and let the caller abandon the *run*, not the item. An out-of-credit 402
    arrives per request and looks exactly like a model failure from the outside; without the
    distinction a 2,500-query collection burns the whole set producing nothing and calls it a
    result.

The 429 split is the one that pays for itself here. A burst limit clears in seconds and backoff
is exactly right. OpenRouter's *daily* free-model cap — 50 requests below 10 purchased credits —
clears at midnight UTC, and backing off five times into it buys nothing but half a minute per
call. Over 2,500 queries that is hours of a laptop sleeping its way through a wall.

COST IS PASSED THROUGH, NEVER RECOMPUTED

Where the provider reports a real `cost` it is recorded verbatim. Token-price arithmetic is how
you find out afterwards that reasoning tokens were billed separately. Where a provider does not
price its calls (`Provider.prices` is False) the caller records the absence rather than a zero,
because a confident $0.0000 is a measurement and "we cannot price this" is not.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Groq sits behind Cloudflare, which rejects urllib's default `Python-urllib/3.x` agent with a
# 403 "error code: 1010" that looks exactly like a bad key. It is not: the same key works the
# moment the request looks like a browser. Recorded here rather than fixed at the call site
# because the next person to see 1010 will otherwise spend the afternoon rotating credentials.
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible chat-completions endpoint.

    Three ship because the account situation demanded it, not for completeness: an OpenRouter key
    that runs out of credit does not stop the project if the same code can point at NVIDIA NIM or
    Groq. They all speak the same wire format, so the only thing that varies is this record.
    """

    name: str
    url: str
    env: str
    headers: dict = field(default_factory=dict)
    # Whether the provider returns a real `cost` per call. OpenRouter does; NIM and Groq do not,
    # and recording their silence as $0.00 would turn "we cannot price this" into a measurement.
    prices: bool = True


PROVIDERS = {
    p.name: p for p in (
        Provider("openrouter", OPENROUTER_URL, "OPENROUTER_API_KEY",
                 {"X-Title": "X-Recall"}, prices=True),
        Provider("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions",
                 "NVIDIA_API_KEY", prices=False),
        Provider("groq", "https://api.groq.com/openai/v1/chat/completions",
                 "GROQ_API_KEY", {"User-Agent": BROWSER_UA}, prices=False),
        # An OpenAI-compatible aggregator, carried over from X-World with its measurement intact:
        # on a zero-balance key only the *flash* tiers answer — `qwen3.8-flash` and
        # `glm-5.3-flash`. Everything above them (`glm-5.3`, `qwen3.8-max`, `deepseek-v4-pro`,
        # `kimi-k3`) returns HTTP 402 with `available_balance_usd: 0.000000`, which is in
        # FATAL_HTTP, so a collection pointed at a paid model here stops on query 1 rather than
        # writing 554 identical errors and reporting them as a teacher that failed everything.
        #
        # It DOES return a per-call `cost` — measured 2026-09-13, 1e-05 on a three-token reply and
        # $0.0010 across the 100-query agreement gate. X-World's table says otherwise and was
        # right when it was written; the flag is set from this measurement rather than inherited,
        # which is why the two projects disagree. Read the number for what it is: the key carries a
        # zero balance and the calls still succeed, so this is the relay's own accounting for the
        # call, not money that left an account, and it is not the vendor's list price either.
        # `prices=True` puts it in the report labelled as a measurement; suppressing a figure the
        # provider actually returned would be the worse error, as long as nobody reads it as spend.
        #
        # Cavoti is a relay rather than the model's vendor: `served_as` in the response is the only
        # claim about what actually answered and none of it can be checked from here. That is why
        # `name` carries the provider — a `cavoti:glm-5.3-flash` agreement row must never merge
        # with the same model judged somewhere else.
        Provider("cavoti", "https://cavoti.com/v1/chat/completions",
                 "CAVOTI_API_KEY", prices=True),
    )
}

# Codes that say something about the *account or the model*, not about this request. Retrying is
# pointless and so is trying the next query: a run out of credit at query 3 is still out of credit
# at query 2,500.
FATAL_HTTP = frozenset({401, 402, 403, 404})


class FatalProviderError(RuntimeError):
    """The provider refused in a way the rest of the run cannot recover from.

    Separate from a plain RuntimeError so the collector can tell "this query died" from "stop now"
    without parsing an error string.
    """


def exhausted_quota(detail: str) -> str | None:
    """Is this 429 the *daily* quota rather than a burst limit? If so, when does it reset?

    The two arrive under the same status code and want opposite handling — see the module
    docstring. Returns the reset time as text, or None when the 429 is worth retrying.
    """
    try:
        err = json.loads(detail).get("error") or {}
    except (ValueError, AttributeError):
        return None
    meta = err.get("metadata") or {}
    source = str(meta.get("limit_source") or "")
    if "daily" not in source and "per-day" not in str(err.get("message") or ""):
        return None
    reset = (meta.get("headers") or {}).get("X-RateLimit-Reset")
    try:                                  # OpenRouter sends epoch milliseconds
        stamp = datetime.fromtimestamp(int(reset) / 1000, tz=timezone.utc)
        return stamp.strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        return "at the provider's next daily reset"


@dataclass
class Reply:
    """One assistant turn, normalised.

    `text` is whatever the model wrote, unparsed. Parsing an ordering out of it is the collector's
    job, not the client's: a model that answers in prose instead of the requested format is a
    *judgment* that has to be counted and reported, and swallowing it here would delete the only
    evidence that the prompt needs work.
    """

    text: str = ""
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


class ScriptedModel:
    """Replays a fixed list of replies. How the collector is tested without spending money.

    Not a mock in the testing sense — it is the instrument that lets `tests/test_judgments.py`
    assert the parser, the agreement arithmetic and the budget gate against known replies. A
    collector whose parsing is only ever exercised against a live API is a collector whose
    malformed-response path is untested at the moment it matters.

    Deliberately blind to the messages it is handed: a scripted model that reacted to its input
    would be a second, untested policy hiding inside the fixture.
    """

    def __init__(self, replies, name: str = "scripted", cost: float = 0.0):
        self.replies = list(replies)
        self.name = name
        self.cost = cost
        self.i = 0
        self.calls: list[list[dict]] = []      # what it was asked, for tests that assert prompts

    def complete(self, messages) -> Reply:
        assert self.i < len(self.replies), (
            f"{self.name}: asked for reply {self.i + 1} but the script has {len(self.replies)} — "
            "the caller is making more calls than the test accounted for")
        self.calls.append(list(messages))
        text = self.replies[self.i]
        self.i += 1
        return Reply(text=text, finish_reason="stop",
                     usage={"cost": self.cost, "priced": True, "model": self.name})


class ChatModel:
    """Chat completions over any OpenAI-compatible endpoint, with retries that suit a free tier."""

    def __init__(self, model: str, api_key: str | None = None, *, provider: str = "openrouter",
                 temperature: float = 0.0, max_tokens: int = 2048, timeout: int = 180,
                 max_retries: int = 5, extra_body: dict | None = None):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; have {sorted(PROVIDERS)}")
        self.provider = PROVIDERS[provider]
        self.model = model
        # The provider is part of the identity: the same open-weight model is served by more than
        # one of these, and an agreement table that named only the model would silently merge two.
        self.name = f"{self.provider.name}:{model}"
        self.api_key = api_key or load_api_key(self.provider.env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def complete(self, messages) -> Reply:
        # temperature 0 by default. A judgment collected at a sampling temperature is not
        # reproducible, and the agreement rate reported from it would not be either.
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra_body}
        data = self._post(body)
        choice = data["choices"][0]
        usage = dict(data.get("usage") or {})
        usage["model"] = data.get("model", self.model)
        usage["priced"] = self.provider.prices
        return Reply(text=(choice.get("message") or {}).get("content") or "",
                     usage=usage, finish_reason=choice.get("finish_reason"))

    # ── transport ────────────────────────────────────────────────────────────────────────────
    def _post(self, body: dict) -> dict:
        """POST with backoff on the failures worth retrying and none of the others."""
        payload = json.dumps(body).encode()
        delay = 2.0
        last = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                self.provider.url, data=payload,
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json",
                         **self.provider.headers})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                # OpenRouter can return 200 with an error body when a provider fails mid-stream.
                if "choices" not in data:
                    raise RuntimeError(f"no choices in response: {json.dumps(data)[:300]}")
                return data
            except urllib.error.HTTPError as e:
                # Classify on the WHOLE body and shorten only for the message. Truncating first
                # cost X-World an afternoon: the quota marker sits past 400 characters, so the
                # classifier was handed invalid JSON, declared the 429 retriable, and backed off
                # into a wall.
                raw = e.read().decode(errors="replace")
                detail = raw[:400]
                if e.code in FATAL_HTTP:
                    raise FatalProviderError(f"HTTP {e.code}: {detail}") from None
                if e.code == 429 and (until := exhausted_quota(raw)):
                    raise FatalProviderError(
                        f"HTTP 429: the daily free-model quota is spent; resets {until}") from None
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                if e.code not in (408, 429) and e.code < 500:
                    raise last from None
            except Exception as e:  # noqa: BLE001 — timeouts, transport, malformed body: retriable
                last = e
            if attempt < self.max_retries - 1:
                time.sleep(delay)
                delay *= 2
        # `from last` alone loses the cause at the point it is printed: the collector logs str(e),
        # and "giving up after 5 attempts" with no reason is a bug report nobody can act on.
        raise RuntimeError(
            f"{self.name}: giving up after {self.max_retries} attempts — {last}") from last


def load_api_key(env: str = "OPENROUTER_API_KEY") -> str:
    """Environment first, then a local `.env`. Never a literal in source.

    `.env` is gitignored alongside `*.key` and `credentials.json` (see `.gitignore`); a key pasted
    into a module is a key in the history of a repo that is meant to be published.

    Deliberately does NOT look in a sibling project's `.env`. X-World has one with the same key in
    it, and reaching across would make this repo's behaviour depend on a directory that is not
    part of it — the kind of thing that works on this laptop and nowhere else.
    """
    if os.environ.get(env):
        return os.environ[env]
    dotenv = Path(__file__).resolve().parents[1] / ".env"
    if dotenv.exists():
        for line in dotenv.read_text().splitlines():
            if line.strip().startswith(f"{env}="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(
        f"{env} is not set and {dotenv} does not carry it. Write it there as "
        f"`{env}=...` (the file is gitignored).")
