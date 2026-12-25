"""A second, complete ledger with ONE real bug (BREAK).

It never lets C + R go above B, and C is always the exact sum of the actual charges.
Find the bug by measuring the ledger while it runs. Do not diff it against your own.
Fix it in place; tests/test_break.py tells you when it is gone.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass


class LedgerError(Exception):
    pass


@dataclass(frozen=True)
class Admission:
    ok: bool
    id: int | None
    failing: tuple[str, ...]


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
            failing = []
            for r, amount in q.items():
                self._r[r] += amount
                if self._c[r] + self._r[r] > self.limits[r]:
                    failing.append(r)
            if failing:
                for r in failing:
                    self._r[r] -= q[r]
                return Admission(False, None, tuple(sorted(failing)))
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
