"""Reservation ledger and deadline rule (Lesson 12.3).

All amounts are integers: calls, attempts, tokens, micro-USD (1 USD = 1_000_000).
Integers make `C + R + q <= B` exact at the boundary.

For each resource r the ledger keeps:
    limits[r]     B_r   the limit
    committed[r]  C_r   charges already reconciled
    reserved[r]   R_r   holds for admitted actions whose charge is not known yet
Invariant at all times: C_r + R_r <= B_r.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass


class LedgerError(Exception):
    """The caller used the ledger wrongly. Raise it without changing any state."""


@dataclass(frozen=True)
class Admission:
    ok: bool
    id: int | None              # ticket for reconcile/hold/charge_in_full; None if rejected
    failing: tuple[str, ...]    # every resource that did not fit, sorted; () if admitted


def model_call_reservation(input_tokens: int, max_output_tokens: int,
                           in_uusd: int, out_uusd: int) -> dict[str, int]:
    """Worst-case charge of one model call, given prices in micro-USD per token.

    Return keys: model_calls, tokens, cost_uusd. `tokens` counts input plus output.
    The same function gives the actual charge when you pass the real output count.
    """
    return {"model_calls": 1, "tokens": input_tokens + max_output_tokens,
            "cost_uusd": input_tokens * in_uusd + max_output_tokens * out_uusd}


def tool_call_reservation(price_uusd: int, inner_retries: int) -> dict[str, int]:
    """Worst-case charge of ONE logical tool call. Keys: tool_attempts, cost_uusd."""
    attempts = 1 + inner_retries
    return {"tool_attempts": attempts, "cost_uusd": attempts * price_uusd}


def effective_timeout(sdk_timeout_s: float, deadline_s: float, now_s: float, reserve_s: float) -> float:
    """Timeout for a child call, in seconds. Never negative; 0.0 means 'do not dispatch'."""
    return max(0.0, min(sdk_timeout_s, deadline_s - now_s - reserve_s))


class BudgetLedger:
    def __init__(self, limits: dict[str, int]):
        self.limits = dict(limits)
        self._c = dict.fromkeys(limits, 0)
        self._r = dict.fromkeys(limits, 0)
        self._open: dict[int, dict[str, int]] = {}
        self._held: set[int] = set()
        self._next = 1
        self._lock = threading.Lock()

    @property
    def committed(self) -> dict[str, int]:
        return dict(self._c)

    @property
    def reserved(self) -> dict[str, int]:
        return dict(self._r)

    def held(self) -> set[int]:
        return set(self._held)

    def admit(self, q: dict[str, int]) -> Admission:
        if any(r not in self.limits or amount < 0 for r, amount in q.items()):
            raise LedgerError(f"bad reservation {q}")
        with self._lock:
            failing = tuple(sorted(r for r, amount in q.items()
                                   if self._c[r] + self._r[r] + amount > self.limits[r]))
            if failing:
                return Admission(False, None, failing)
            for r, amount in q.items():
                self._r[r] += amount
            ticket, self._next = self._next, self._next + 1
            self._open[ticket] = dict(q)
            return Admission(True, ticket, ())

    def _close(self, ticket: int, actual: dict[str, int]) -> None:
        q = self._open.get(ticket)
        if q is None:
            raise LedgerError(f"ticket {ticket} is not open")
        if any(amount > q.get(r, 0) or amount < 0 for r, amount in actual.items()):
            raise LedgerError(f"charge {actual} exceeds reservation {q}")
        for r, amount in q.items():
            self._r[r] -= amount
            self._c[r] += actual.get(r, 0)
        del self._open[ticket]
        self._held.discard(ticket)

    def reconcile(self, ticket: int, actual: dict[str, int]) -> None:
        with self._lock:
            self._close(ticket, actual)

    def hold(self, ticket: int) -> None:
        with self._lock:
            if ticket not in self._open:
                raise LedgerError(f"ticket {ticket} is not open")
            self._held.add(ticket)

    def charge_in_full(self, ticket: int) -> None:
        with self._lock:
            self._close(ticket, dict(self._open.get(ticket, {})))
