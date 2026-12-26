"""Reference: alerts scored against incidents and money (Lesson 8.3, Worked Example 3)."""
from __future__ import annotations


def open_alerts(flags, cooldown: int) -> list[int]:
    days, quiet_until = [], -1
    for day, flag in enumerate(flags):
        if flag and day >= quiet_until:
            days.append(day)
            quiet_until = day + cooldown
    return days


def score_alerts(alert_days, incidents, grace: int = 0) -> dict:
    hit = [[d for d in alert_days if s <= d <= e + grace] for s, e in incidents]
    true = {d for h in hit for d in h}
    flagged = sum(bool(h) for h in hit)
    delays = [min(h) - s for h, (s, _) in zip(hit, incidents) if h]
    return {"alerts": len(alert_days), "false_alerts": len(set(alert_days) - true), "flagged": flagged,
            "incidents": len(incidents),
            "precision": len(true) / len(alert_days) if alert_days else None,
            "recall": flagged / len(incidents) if incidents else None,
            "mean_delay": sum(delays) / len(delays) if delays else None}


def alert_cost(alerts: int, flagged: int, incidents: int, hours: float, rate: float, miss_cost: float) -> dict:
    investigation, missed = alerts * hours * rate, (incidents - flagged) * miss_cost
    return {"investigation": investigation, "missed": missed, "total": investigation + missed}
