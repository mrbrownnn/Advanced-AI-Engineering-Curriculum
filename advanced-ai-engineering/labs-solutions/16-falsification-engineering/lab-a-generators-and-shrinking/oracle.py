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

from collections import Counter
from typing import NamedTuple

INVARIANTS = ("INV-NO-EFFECT-AFTER-CANCEL", "INV-ONE-EFFECT",
              "INV-ACKED-IMPLIES-EFFECT", "INV-TERMINAL-KNOWN")

_BOUNDARIES = (("crash_mid", "crash_between"), ("ack_lost", "ack_lost_after_commit"),
               ("dup_late", "dup_delivery"), ("req_lost", "req_lost_before_receiver"))


class Signature(NamedTuple):
    invariant: str
    boundary: str
    effects: int


def violations(outcome) -> list[Signature]:
    """Every violated (invariant, intent) pair of one payments.Outcome.

    Sorted by invariant priority, then by the order intents appear. A harness
    error is not a violation of the contract: return [] for it.
    """
    if outcome.harness_error:
        return []
    cancelled, after_cancel, sent = set(), set(), {}
    for event in outcome.events:
        kind, intent = event[0], event[1]
        if kind == "cancel":
            cancelled.add(intent)
        elif kind == "commit" and intent in cancelled:
            after_cancel.add(intent)
        elif kind == "send":
            sent.setdefault(intent, set()).add(event[3])
    effects = Counter(e.intent for e in outcome.ledger)
    found = []
    for order, (intent, belief) in enumerate(outcome.client.items()):
        boundary = next((name for fault, name in _BOUNDARIES if fault in sent.get(intent, ())), "none")
        n = effects[intent]
        broken = (intent in after_cancel, n > 1, belief == "OK" and n == 0, belief == "UNKNOWN")
        for rank, bad in enumerate(broken):
            if bad:
                found.append((rank, order, Signature(INVARIANTS[rank], boundary, n)))
    return [s for _, _, s in sorted(found)]


def signature(outcome) -> Signature | None:
    """The first element of violations(outcome), or None."""
    found = violations(outcome)
    return found[0] if found else None
