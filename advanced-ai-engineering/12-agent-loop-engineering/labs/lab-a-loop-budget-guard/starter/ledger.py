"""Reservation ledger and deadline rule (Lesson 12.3). Fill the bodies.

All amounts are integers: calls, attempts, tokens, micro-USD (1 USD = 1_000_000).
Integers make `C + R + q <= B` exact at the boundary.

For each resource r the ledger keeps:
    limits[r]     B_r   the limit
    committed[r]  C_r   charges already reconciled
    reserved[r]   R_r   holds for admitted actions whose charge is not known yet
Invariant at all times: C_r + R_r <= B_r.
"""
from __future__ import annotations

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
    raise NotImplementedError("HINT: before dispatch, which output count can the controller be sure of?")


def tool_call_reservation(price_uusd: int, inner_retries: int) -> dict[str, int]:
    """Worst-case charge of ONE logical tool call. Keys: tool_attempts, cost_uusd."""
    raise NotImplementedError("HINT: how many physical attempts can one logical call turn into?")


def effective_timeout(sdk_timeout_s: float, deadline_s: float, now_s: float, reserve_s: float) -> float:
    """Timeout for a child call, in seconds. Never negative; 0.0 means 'do not dispatch'."""
    raise NotImplementedError("HINT: Lesson 12.3, remaining deadline. A child never gets a fresh timeout.")


class BudgetLedger:
    def __init__(self, limits: dict[str, int]):
        """limits: resource -> B_r. Read-only views `committed` and `reserved` must
        have the same keys as `limits` and start at 0."""
        self.limits = dict(limits)
        raise NotImplementedError("HINT: C and R per resource, open tickets, and something that makes admit atomic")

    @property
    def committed(self) -> dict[str, int]:
        """A copy of C."""
        raise NotImplementedError("HINT: return a copy so callers cannot edit the ledger")

    @property
    def reserved(self) -> dict[str, int]:
        """A copy of R."""
        raise NotImplementedError("HINT: return a copy so callers cannot edit the ledger")

    def admit(self, q: dict[str, int]) -> Admission:
        """Admit the action only if C_r + R_r + q_r <= B_r for EVERY r in q.

        Admitted: R += q, return a new ticket. Rejected: nothing changes, and
        `failing` lists every resource that did not fit. Several threads may call
        this at once. A resource without a limit, or a negative amount, is a
        LedgerError: an unmetered charge is a bug, not a free one.
        """
        raise NotImplementedError("HINT: two branches must not both read the same R")

    def reconcile(self, ticket: int, actual: dict[str, int]) -> None:
        """The charge is known: C += actual, R -= q. A resource missing from `actual`
        was charged 0. LedgerError if the ticket is unknown or already closed, or if
        any charge exceeds its reservation (then q was not a worst case)."""
        raise NotImplementedError("HINT: a ticket closes exactly once")

    def hold(self, ticket: int) -> None:
        """The call was cancelled or timed out and its charge is unknown. The
        reservation stays in R. A later reconcile or charge_in_full closes it."""
        raise NotImplementedError("HINT: what may the provider still bill you for?")

    def charge_in_full(self, ticket: int) -> None:
        """No usage record will arrive: commit the whole reservation and close the ticket."""
        raise NotImplementedError("HINT: the safe assumption is the worst case")

    def held(self) -> set[int]:
        """Tickets marked by hold() and not closed yet."""
        raise NotImplementedError("HINT: these need a usage record")
