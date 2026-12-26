"""System under test: a small payment service with a client and a receiver.

Provided plumbing for Labs A, C and D. It is a toy model (synthetic), not a real
payment system. It contains known faults. Your job is to find and describe them,
so read it as you would read any dependency: it tells you what can happen, not
whether that is correct.

Receiver: opened accounts, a ledger of committed effects, a dedupe table keyed by
effect_id. Client: transfer(intent, account, amount) with a bounded retry after a
timeout. One fault is chosen per attempt:

    none      the request arrives and the reply arrives
    req_lost  lost before the receiver
    ack_lost  the receiver handles it, the reply is lost, the client times out
    crash_mid the receiver crashes between its commit step and its reply step
    dup_late  delivered and answered now; a second copy arrives after the last step

`run` executes one trace and returns everything that happened. It judges nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DOMAIN_FAULTS = ("none", "req_lost", "ack_lost")          # simplest first
ALL_FAULTS = DOMAIN_FAULTS + ("crash_mid", "dup_late")
AMOUNT_RANGE = (1, 100)


@dataclass(frozen=True)
class Step:
    """One action. kind is "open", "read", "note" or "transfer".

    faults[i] is the fault on attempt i+1. cancel_after=1 means the user asks to
    cancel after attempt 1 returns (0 = never).
    """
    kind: str
    account: str = ""
    text: str = ""
    intent: str = ""
    amount: int = 0
    faults: tuple = ("none", "none")
    cancel_after: int = 0


Trace = tuple  # tuple[Step, ...]


def open_account(account):
    return Step("open", account=account)


def read(account):
    return Step("read", account=account)


def note(text):
    return Step("note", text=text)


def transfer(intent, account, amount, faults=("none", "none"), cancel_after=0):
    return Step("transfer", account=account, intent=intent, amount=amount,
                faults=tuple(faults), cancel_after=cancel_after)


def show(trace) -> str:
    """Readable one-line-per-step form of a trace."""
    out = []
    for i, s in enumerate(trace, 1):
        if s.kind == "transfer":
            tail = f", cancel_after={s.cancel_after}" if s.cancel_after else ""
            out.append(f"{i} transfer({s.intent}, {s.account}, {s.amount}, faults=({', '.join(s.faults)}){tail})")
        else:
            out.append(f"{i} {s.kind}({s.account or s.text})")
    return "\n".join(out)


@dataclass(frozen=True)
class Config:
    """Behaviour switches of the client and receiver. BUGGY is the shipped service."""
    new_id_per_attempt: bool = True
    max_attempts: int = 2
    recheck_cancel: bool = False
    dedupe: bool = True
    dedupe_by_attempt: bool = False
    dedupe_capacity: int = 1000
    dedupe_as_list: bool = False
    ack_before_commit: bool = False


BUGGY = Config()
FIXED = Config(new_id_per_attempt=False, recheck_cancel=True)


@dataclass(frozen=True)
class Effect:
    """One committed ledger entry."""
    intent: str
    effect_id: str
    account: str
    amount: int


@dataclass
class Outcome:
    """What one execution produced.

    harness_error: None, or why the trace could not be executed (NO_ACCOUNT,
    BAD_AMOUNT, DUPLICATE_INTENT). ledger is receiver-side truth. client maps an
    intent to what the client believes: OK, UNKNOWN or CANCELLED. events is the
    ordered log: ("send", intent, attempt, fault), ("cancel", intent),
    ("commit", intent, attempt), ("dup", intent, attempt).
    """
    harness_error: str | None = None
    ledger: list = field(default_factory=list)
    client: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


class _Receiver:
    def __init__(self, config: Config, out: Outcome):
        self.config, self.out = config, out
        self.accounts: set[str] = set()
        self.seen: list = []   # dedupe keys, oldest first

    def commit(self, effect_id, attempt, step):
        cfg = self.config
        key = (effect_id, attempt) if cfg.dedupe_by_attempt else effect_id
        if cfg.dedupe:
            known = any(k == key for k in self.seen) if cfg.dedupe_as_list else key in set(self.seen)
            if known:
                return
        self.seen.append(key)
        del self.seen[:-cfg.dedupe_capacity]
        self.out.ledger.append(Effect(step.intent, effect_id, step.account, step.amount))
        self.out.events.append(("commit", step.intent, attempt))


def run(trace, config: Config = BUGGY, atomic: bool = False) -> Outcome:
    """Execute a trace. Deterministic.

    atomic=True models the shared test mock: commit and reply are one call, so a
    reply cannot be lost and the receiver cannot crash between the two.
    """
    out = Outcome()
    rx = _Receiver(config, out)
    late = []
    for step in trace:
        if step.kind == "open":
            rx.accounts.add(step.account)
            continue
        if step.kind != "transfer":
            continue
        if step.account not in rx.accounts:
            out.harness_error = "NO_ACCOUNT"
        elif not AMOUNT_RANGE[0] <= step.amount <= AMOUNT_RANGE[1]:
            out.harness_error = "BAD_AMOUNT"
        elif step.intent in out.client:
            out.harness_error = "DUPLICATE_INTENT"
        if out.harness_error:
            return out
        out.client[step.intent] = "UNKNOWN"
        cancelled = False
        for attempt in range(1, config.max_attempts + 1):
            if cancelled and config.recheck_cancel:
                out.client[step.intent] = "CANCELLED"
                break
            effect_id = f"{step.intent}-a{attempt}" if config.new_id_per_attempt else step.intent
            fault = step.faults[attempt - 1] if attempt <= len(step.faults) else "none"
            if atomic and fault in ("ack_lost", "crash_mid"):
                fault = "none"
            out.events.append(("send", step.intent, attempt, fault))
            replied = False
            if fault == "crash_mid":
                if config.ack_before_commit:
                    replied = True            # reply left, commit never happened
                else:
                    rx.commit(effect_id, attempt, step)
            elif fault != "req_lost":
                rx.commit(effect_id, attempt, step)
                replied = fault != "ack_lost"
                if fault == "dup_late":
                    late.append((effect_id, attempt, step))
            if replied:
                out.client[step.intent] = "OK"
                break
            if step.cancel_after == attempt:
                cancelled = True
                out.events.append(("cancel", step.intent))
    for effect_id, attempt, step in late:
        out.events.append(("dup", step.intent, attempt))
        rx.commit(effect_id, attempt, step)
    return out
