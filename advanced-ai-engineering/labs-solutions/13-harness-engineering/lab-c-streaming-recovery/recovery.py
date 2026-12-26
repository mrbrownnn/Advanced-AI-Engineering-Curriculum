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
    if result.cancelled:
        return "cancelled"
    if result.timed_out:
        return "deadline"
    if result.status is None:
        return "transport"
    if result.status in (401, 403):
        return "auth"
    if result.status == 429:
        return "rate_limit"
    if result.status >= 500:
        return "overload"
    if response.terminal == "refused":
        return "refusal"
    if response.terminal == "truncated" and response.reason == "length":
        return "truncation"
    if response.terminal != "complete" or not response.calls:
        return "protocol"
    return check(response.calls[min(response.calls)].arguments)


def decide(error_class: str, has_fallback: bool) -> str:
    """Default action. has_fallback: an untried *compatible* target exists.

    ok accept; auth, cancelled, refusal stop (never resend unchanged);
    truncation retry_bigger (a blind resample is not enough);
    overload fallback if possible, else retry;
    deadline, transport, rate_limit, protocol, parse_schema, semantic: retry
    (the budget, not this function, bounds it).
    """
    if error_class == "ok":
        return "accept"
    if error_class in ("auth", "cancelled", "refusal"):
        return "stop"
    if error_class == "truncation":
        return "retry_bigger"
    if error_class == "overload" and has_fallback:
        return "fallback"
    return "retry"


def attempt_timeout(configured_ms: float, deadline_at_ms: float, now_ms: float) -> float:
    """Timeout for the next attempt: never beyond the absolute root deadline, never < 0."""
    return max(0.0, min(configured_ms, deadline_at_ms - now_ms))


class Ledger:
    """One attempt counter shared by every layer of one root request."""

    def __init__(self, max_attempts: int):
        self.max_attempts, self.used = max_attempts, 0

    def try_acquire(self) -> bool:
        """Take one physical dispatch from the budget; False when none is left."""
        if self.used >= self.max_attempts:
            return False
        self.used += 1
        return True


def layered_dispatches(limits, ledger: Ledger | None = None) -> int:
    """Worst case (every dispatch fails) for nested retry layers.

    limits: attempts per layer, outermost first. Return physical dispatches made.
    With a ledger, each physical dispatch must acquire from it.
    """
    if not limits:
        return int(ledger is None or ledger.try_acquire())
    return sum(layered_dispatches(limits[1:], ledger) for _ in range(limits[0]))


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
    deadline = clock.now + budget.deadline_ms
    ledger = Ledger(budget.max_attempts)
    out = Outcome("deadline")
    usable = [t for i, t in enumerate(targets) if i == 0 or t.compatible]
    current, limit, billed = 0, policy.max_output_tokens, 0
    while clock.now < deadline and billed < budget.max_tokens and ledger.try_acquire():
        target = usable[current]
        start, timeout = clock.now, attempt_timeout(policy.attempt_timeout_ms, deadline, clock.now)
        result = target.provider.attempt(clock, timeout, limit)
        response = stream.assemble(result.chunks, result.cancelled)
        cls = classify(result, response, check)
        action = decide(cls, current + 1 < len(usable))
        billed += result.tokens
        out.attempts.append(Attempt(target.name, start, timeout, clock.now, limit, cls, result.tokens, action))
        out.status = "accepted" if action == "accept" else cls
        if action == "accept":
            out.value = response.calls[min(response.calls)].arguments
        if action in ("accept", "stop") or ledger.used >= budget.max_attempts:
            break
        if action == "fallback":
            current += 1
        if action == "retry_bigger":
            limit *= 2
        wait = max(policy.backoff_ms, result.retry_after_ms or 0)
        if clock.now + wait >= deadline:
            break
        clock.sleep(wait)
    return out
