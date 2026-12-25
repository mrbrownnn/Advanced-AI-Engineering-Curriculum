"""Rollback used by the on-call script."""
from __future__ import annotations

from system import NEW, OLD


def _to_v3(record: dict) -> dict | None:
    if len(record["refund_splits"]) > 1:
        return None
    return {"id": record["id"], "schema": "order_v3", "session": record["session"],
            "currency": record["currency"], "amount": record["amount_cents"] / 100}


def run_rollback(system) -> dict:
    """Roll back to the old version and report what was repaired."""
    system.set_route(OLD)
    repinned = system.pinned_sessions(NEW)
    for sid in repinned:
        system.repin(sid, OLD)

    converted, quarantined = [], []
    for rec in [r for r in system.list_records() if r["schema"] == "order_v4"]:
        fixed = _to_v3(rec)
        if fixed is None:
            system.quarantine(rec["id"])
            quarantined.append(rec["id"])
        else:
            system.replace(fixed)
            converted.append(rec["id"])

    report = {"converted": converted, "quarantined": quarantined, "repinned": repinned}
    system.log({"action": "rollback", "from": NEW, "to": OLD, **report})
    return report
