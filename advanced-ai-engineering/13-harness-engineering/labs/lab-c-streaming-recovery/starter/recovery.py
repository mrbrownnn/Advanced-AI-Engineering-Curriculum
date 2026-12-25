"""Error classification and recovery under one root budget."""
from __future__ import annotations

from dataclasses import dataclass, field

import stream

CLASSES = ("ok", "auth", "transport", "rate_limit", "overload", "deadline", "cancelled",
           "truncation", "protocol", "parse_schema", "refusal", "semantic")
ACTIONS = ("accept", "retry", "retry_bigger", "fallback", "stop")


@dataclass(frozen=True)
class Target:
    name: str
    provider: object           # has .attempt(clock, timeout_ms, max_output_tokens)
    compatible: bool = True    # proven by capability probes (LAB A)


@dataclass(frozen=True)
class Budget:
    max_attempts: int = 3
    deadline_ms: float = 10_000    # from the start of the root request
    max_tokens: int = 1000         # no new attempt once billed tokens reach this


@dataclass(frozen=True)
class Policy:
    attempt_timeout_ms: float = 5000
    backoff_ms: float = 200        # before retry/fallback; a server's retry-after wins if larger
    max_output_tokens: int = 128


@dataclass
class Attempt:
    target: str
    start_ms: float
    timeout_ms: float
    end_ms: float
    max_output_tokens: int
    error_class: str
    tokens: int
    action: str


@dataclass
class Outcome:
    status: str                # "accepted" or the class that ended the request
    value: dict | None = None
    attempts: list = field(default_factory=list)


def classify(result, response: stream.Response, check) -> str:
    """Name the failure class of one attempt, earliest boundary first.

    result: wire.AttemptResult. response: the assembled stream. check(args) returns
    "ok", "parse_schema" or "semantic" for the arguments of a complete tool call.
    Order: cancelled; timed out (deadline); no response (transport); 401/403 (auth);
    429 (rate_limit); 5xx (overload); then the stream terminal state: refused,
    truncation (the provider said so), otherwise a stream that did not complete is
    "protocol"; only a complete response reaches check().
    """
    raise NotImplementedError("HINT: name the earliest boundary that failed")


def decide(error_class: str, has_fallback: bool) -> str:
    """Default action. has_fallback: an untried *compatible* target exists.

    ok accept; auth, cancelled, refusal stop (never resend unchanged);
    truncation retry_bigger (a blind resample is not enough);
    overload fallback if possible, else retry;
    deadline, transport, rate_limit, protocol, parse_schema, semantic: retry
    (the budget, not this function, bounds it).
    """
    raise NotImplementedError("HINT: which failures are unchanged by sending the same thing again?")


def attempt_timeout(configured_ms: float, deadline_at_ms: float, now_ms: float) -> float:
    """Timeout for the next attempt: never beyond the absolute root deadline, never < 0."""
    raise NotImplementedError("HINT: which clock does each attempt read?")


class Ledger:
    """One attempt counter shared by every layer of one root request."""

    def __init__(self, max_attempts: int):
        self.max_attempts, self.used = max_attempts, 0

    def try_acquire(self) -> bool:
        """Take one physical dispatch from the budget; False when none is left."""
        raise NotImplementedError("HINT: one counter, decremented by every physical dispatch")


def layered_dispatches(limits, ledger: Ledger | None = None) -> int:
    """Worst case (every dispatch fails) for nested retry layers.

    limits: attempts per layer, outermost first. Return physical dispatches made.
    With a ledger, each physical dispatch must acquire from it.
    """
    raise NotImplementedError("HINT: layers multiply; a shared ledger does not")


def run_with_recovery(targets, clock, check, budget: Budget = Budget(), policy: Policy = Policy()) -> Outcome:
    """Drive attempts until one is accepted, the class says stop, or the budget ends.

    - One absolute deadline = clock.now at entry + budget.deadline_ms. Each attempt gets
      attempt_timeout(...). Never start an attempt, or sleep, at or past the deadline:
      if the wait would reach it, give up with the last class.
    - Start with targets[0]. "fallback" moves to the next compatible target.
    - "retry_bigger" doubles max_output_tokens for the next attempt.
    - Back off between attempts with clock.sleep (policy.backoff_ms or the larger
      retry_after_ms).
    - Record every attempt. status is "accepted" (value = arguments) or the last class.
    """
    raise NotImplementedError("HINT: one absolute deadline, one ledger, every attempt recorded")
