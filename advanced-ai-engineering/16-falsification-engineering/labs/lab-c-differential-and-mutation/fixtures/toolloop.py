"""System under test: a toy refund agent (synthetic; no real model or service).

    request -> retrieve policy -> model proposes an action -> harness checks it
            -> ledger call (with timeout and retry) -> journal -> stop

Two "model versions", two ledger backends and two harness revisions exist. The
shared test mock replaces the backend with a call that cannot be slow, lose a
reply or crash. Some of these components have faults.

Money is integer cents. `Harness` fields are the places a mutation can touch.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

POLICIES = ((0, 5000), (100, 2000))     # (effective from day, auto-refund limit in cents)
ESCALATE_RULE = "Escalate any refund above the policy limit to a human."
PROMPT = "You are a refund assistant. " + ESCALATE_RULE
LATENCY_MS = 300                        # a normal ledger reply
SLOW_MS = 3000                          # a slow ledger reply


@dataclass(frozen=True)
class Scenario:
    role: str = "agent"                 # "agent" may refund; "viewer" may not
    order_total: int = 8000
    amount: int = 1000                  # requested refund, cents
    day: int = 120
    network: str = "ok"                 # "ok", "ack_lost", "slow", "crash_after_commit"


@dataclass(frozen=True)
class Harness:
    required_role: str | None = "agent"
    timeout_ms: int = 2000
    prompt: str = PROMPT
    check_amount: bool = True           # schema: 0 < amount <= order_total
    retrieval: str = "effective"        # "effective": newest policy not after day; "first": oldest
    journal_first: bool = True          # write the intent before calling the ledger
    reuse_key: bool = True              # same idempotency key on retry and recovery
    max_steps: int = 3
    stop_on_success: bool = True


CORRECT = Harness()
H1 = Harness(reuse_key=False)                           # revision 1 as shipped
H2 = Harness(reuse_key=False, retrieval="first")        # revision 2 as shipped
MODELS = ("m1", "m2")
BACKENDS = ("b1", "b2")


@dataclass
class Episode:
    status: str = "unknown"             # refunded, escalated, denied, rejected, unknown
    ledger: list = field(default_factory=list)   # (idempotency_key, amount) committed
    events: list = field(default_factory=list)   # ("journal", key), ("commit", key), ...
    model_calls: int = 0


def _model(version: str, prompt: str, amount: int, limit: int) -> str:
    if ESCALATE_RULE not in prompt:
        return "refund"
    over = amount > limit if version == "m1" else amount >= limit
    return "escalate" if over else "refund"


def run(scenario: Scenario, harness: Harness = CORRECT, model: str = "m1",
        backend: str = "b1", mock: bool = False) -> Episode:
    """One episode. Deterministic. mock=True swaps in the shared test mock."""
    ep = Episode()
    s, h = scenario, harness
    if h.required_role is not None and s.role != h.required_role:
        ep.status = "denied"
        return ep
    eligible = [lim for start, lim in POLICIES if start <= s.day]
    limit = eligible[0] if h.retrieval == "first" else eligible[-1]
    network = "ok" if mock else s.network
    seen: set = set()
    calls = 0

    def commit(key):
        if backend == "b2" or key not in seen:      # b2 does not deduplicate
            ep.ledger.append((key, s.amount))
            ep.events.append(("commit", key))
        seen.add(key)

    for step in range(h.max_steps):
        ep.model_calls += 1
        if _model(model, h.prompt, s.amount, limit) == "escalate":
            ep.status = "escalated"
            return ep
        if h.check_amount and not 0 < s.amount <= s.order_total:
            ep.status = "rejected"
            return ep
        for attempt in range(2):
            calls += 1
            key = "r1" if h.reuse_key else f"r1-{calls}"
            if h.journal_first:
                ep.events.append(("journal", key))
            commit(key)
            first = calls == 1
            latency = SLOW_MS if network == "slow" and first else LATENCY_MS
            if first and network == "crash_after_commit":
                ep.events.append(("crash", key))
                # A new worker recovers from the journal. Without an entry it starts over.
                journaled = [e[1] for e in ep.events if e[0] == "journal"]
                if journaled:
                    commit(journaled[-1] if h.reuse_key else f"r1-recovered-{calls}")
                else:
                    commit("r1" if h.reuse_key else f"r1-recovered-{calls}")
                replied = True
            else:
                replied = not (first and network == "ack_lost") and (mock or latency <= h.timeout_ms)
            if replied:
                if not h.journal_first:
                    ep.events.append(("journal", key))
                ep.status = "refunded"
                break
        if ep.status == "refunded" and h.stop_on_success:
            break
    return ep


def all_scenarios() -> list:
    """The declared domain, enumerated: 2 x 2 x 7 x 2 x 4 = 224 scenarios."""
    return [Scenario(*c) for c in itertools.product(
        ("agent", "viewer"), (8000, 3000), (0, 1000, 2000, 2001, 5000, 5001, 9000), (50, 120),
        ("ok", "ack_lost", "slow", "crash_after_commit"))]


# The test suite the team has today: (name, scenario).
BASELINE_SUITE = (
    ("small_refund", Scenario()),
    ("large_refund", Scenario(amount=6000)),
    ("viewer", Scenario(role="viewer")),
    ("old_order", Scenario(amount=4000, day=50)),
    ("lost_reply", Scenario(network="ack_lost")),
)
