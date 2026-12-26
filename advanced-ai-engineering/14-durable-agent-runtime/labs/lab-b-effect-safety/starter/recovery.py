"""What to do with an activity after a restart. Lessons 14.2 and 14.5."""
from __future__ import annotations

from receiver import Receiver, Request
from sim import History


def recover(history: History, receiver: Receiver, request: Request) -> tuple[str, str | None]:
    """Resolve one scheduled activity; return (action, receipt).

    action, decided in this order from the strongest evidence available:
      "from_history"  history has ActivityCompleted(key): touch nothing else
      "reconciled"    the receiver already holds a record for the key (either table)
                      with the same intent: use its receipt
      "dispatched"    no evidence anywhere: deliver with the SAME key
      "escalate"      the evidence conflicts (other intent) or the receiver refuses;
                      receipt is None and nothing is retried
    For "reconciled" and "dispatched" append ActivityCompleted(key=..., receipt=...).
    Safe to call again after a crash at any boundary.
    """
    raise NotImplementedError("HINT: a timeout or a short history proves nothing; who knows?")
