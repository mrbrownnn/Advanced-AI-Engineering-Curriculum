"""State-aware rollback (Lesson 17.6)."""
from __future__ import annotations

from system import NEW, OLD


def convert(record: dict) -> dict | None:
    """Turn an order_v4 record into order_v3 without losing information.

    order_v3 has no place for more than one refund split: return None then.
    A record that is already order_v3 is returned unchanged. The input is not
    modified.
    """
    if record["schema"] == "order_v3":
        return dict(record)
    if len(record["refund_splits"]) > 1:
        return None
    return {"id": record["id"], "schema": "order_v3", "session": record["session"],
            "currency": record["currency"], "amount": record["amount_cents"] / 100}


def rollback(system, old: str = OLD, new: str = NEW) -> dict:
    """Roll the service back so that the old version can read everything, including
    after all remaining traffic has finished.

    Convert what can be converted, quarantine the rest, hand over sessions pinned to
    `new`, and append one ledger entry with system.log.

    Returns {"converted": [ids], "quarantined": [ids], "repinned": [session ids]}.
    """
    system.set_route(old)
    repinned = system.pinned_sessions(new)
    for sid in repinned:
        system.repin(sid, old)
    while system.in_flight(new):
        system.wait()
    converted, quarantined = [], []
    for rec in system.list_records():
        if rec["schema"] == "order_v3":
            continue
        fixed = convert(rec)
        if fixed is None:
            system.quarantine(rec["id"])
            quarantined.append(rec["id"])
        else:
            system.replace(fixed)
            converted.append(rec["id"])
    report = {"converted": converted, "quarantined": quarantined, "repinned": repinned}
    system.log({"action": "rollback", "from": new, "to": old, **report})
    return report
