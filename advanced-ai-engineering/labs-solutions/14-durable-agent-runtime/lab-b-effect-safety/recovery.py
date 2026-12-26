"""Reference: resolve an activity after restart."""
from __future__ import annotations

from receiver import Receiver, Request, intent_hash
from sim import History, drive


def recover(history: History, receiver: Receiver, request: Request) -> tuple[str, str | None]:
    for event in history.events:
        if event["type"] == "ActivityCompleted" and event["key"] == request.key:
            return "from_history", event["receipt"]
    action, receipt = None, None
    for table in ("idem", "ledger"):
        record = receiver.lookup(table, request)
        if record:
            if record["hash"] != intent_hash(request.intent):
                return "escalate", None
            action, receipt = "reconciled", record["receipt"]
            break
    if action is None:
        response = drive(receiver.deliver(request))
        if response.status not in ("APPLIED", "REPLAYED"):
            return "escalate", None
        action, receipt = "dispatched", response.receipt
    history.append("ActivityCompleted", key=request.key, receipt=receipt)
    return action, receipt
