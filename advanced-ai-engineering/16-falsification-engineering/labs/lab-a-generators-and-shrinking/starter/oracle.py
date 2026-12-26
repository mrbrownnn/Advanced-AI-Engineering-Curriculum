"""Receiver-side oracle. You write this.

A signature says WHY a case fails: (invariant, boundary, effects).

invariant, in priority order (most severe first):
    INV-NO-EFFECT-AFTER-CANCEL  no commit for an intent after its cancel event
    INV-ONE-EFFECT              at most one ledger entry per intent
    INV-ACKED-IMPLIES-EFFECT    client says OK, so the ledger has an entry
    INV-TERMINAL-KNOWN          the client does not end in UNKNOWN
boundary: the worst fault that was actually SENT for that intent (see the
    "send" events), in this order:
    "crash_between" (crash_mid) > "ack_lost_after_commit" (ack_lost) >
    "dup_delivery" (dup_late) > "req_lost_before_receiver" (req_lost) > "none"
effects: number of ledger entries for that intent.
"""
from __future__ import annotations

from typing import NamedTuple

INVARIANTS = ("INV-NO-EFFECT-AFTER-CANCEL", "INV-ONE-EFFECT",
              "INV-ACKED-IMPLIES-EFFECT", "INV-TERMINAL-KNOWN")


class Signature(NamedTuple):
    invariant: str
    boundary: str
    effects: int


def violations(outcome) -> list[Signature]:
    """Every violated (invariant, intent) pair of one payments.Outcome.

    Sorted by invariant priority, then by the order intents appear. A harness
    error is not a violation of the contract: return [] for it.
    """
    raise NotImplementedError("HINT: judge from outcome.ledger and outcome.events; which field is only the client's belief?")


def signature(outcome) -> Signature | None:
    """The first element of violations(outcome), or None."""
    raise NotImplementedError("HINT: one line on top of violations()")
