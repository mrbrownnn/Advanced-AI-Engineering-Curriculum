"""Alerts scored against incidents and money (Lesson 8.3, Worked Example 3).
"""
from __future__ import annotations


def open_alerts(flags, cooldown: int) -> list[int]:
    """Days on which an alert opens. flags[d] is True when the rule fires on day d.

    After an alert opens on day d, no new one opens before day d + cooldown. If the
    flag is still up on that day, another one opens. So a rule that fires every day
    does not count as one cheap alert.
    """
    raise NotImplementedError("HINT: remember the first day on which a new alert may open")


def score_alerts(alert_days, incidents, grace: int = 0) -> dict:
    """Score alert days against incidents [(start, end), ...], end inclusive.

    An alert is true if it opens in [start, end + grace] of some incident. Keys:
    alerts, false_alerts, flagged (incidents with at least one alert), incidents,
    precision (true alerts / alerts), recall (flagged / incidents), mean_delay
    (mean over flagged incidents of first alert day - start). Use None for a ratio
    or mean with nothing in the denominator.
    """
    raise NotImplementedError("HINT: precision counts alerts, recall counts incidents; two alerts can hit one incident")


def alert_cost(alerts: int, flagged: int, incidents: int, hours: float, rate: float, miss_cost: float) -> dict:
    """{'investigation', 'missed', 'total'}: every alert costs hours * rate, every unflagged incident costs miss_cost."""
    raise NotImplementedError("HINT: Worked Example 3 gives the formula")
