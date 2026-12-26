"""Runs one logical tool call against the ledger.

The SDK retries inside `server.call`. The controller retries the whole SDK call
if it still failed. The server bills every physical attempt.
"""
from __future__ import annotations

from ledger import BudgetExceeded


def run_tool(ledger, principal: str, episode: str, server, sdk_retries: int = 2,
             controller_attempts: int = 2) -> dict:
    """Return {"ok": bool, "attempts": int, "rejected": str | None}."""
    attempts_allowed = 1 + sdk_retries
    total, ok = 0, False
    for _ in range(controller_attempts):
        try:
            rid = ledger.reserve(principal, episode, attempts_allowed * server.price)
        except BudgetExceeded as e:
            return {"ok": False, "attempts": total, "rejected": e.which}
        ok, used = server.call(attempts_allowed)
        ledger.reconcile(rid, used * server.price)
        total += used
        if ok:
            break
    return {"ok": ok, "attempts": total, "rejected": None}
