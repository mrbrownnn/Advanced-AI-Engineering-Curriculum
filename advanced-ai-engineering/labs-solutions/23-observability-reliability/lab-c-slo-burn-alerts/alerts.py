"""Burn-rate arithmetic and a multiwindow evaluator over per-minute (bad, total) pairs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    long_min: int
    short_min: int
    burn: float
    min_events: int = 0         # eligible events required in the long window


def allowance(slo: float) -> float:
    """Allowed bad fraction a = 1 - S. Raise ValueError unless 0 < slo < 1."""
    if not 0 < slo < 1:
        raise ValueError("slo must be in (0, 1)")
    return 1.0 - slo


def alert_burn(budget_fraction: float, period_h: float, window_h: float) -> float:
    """Burn rate B that spends `budget_fraction` of the period's budget in the window."""
    return budget_fraction * period_h / window_h


def max_burn(slo: float) -> float:
    return 1.0 / allowance(slo)


def error_threshold(burn: float, slo: float) -> float:
    """Error ratio at which the burn rate is reached. Raise ValueError if the burn is
    impossible for this SLO (the ratio would exceed 1)."""
    ratio = burn * allowance(slo)
    if ratio > 1 + 1e-12:
        raise ValueError("burn rate is impossible for this SLO")
    return ratio


def fire_time(slo: float, error_ratio: float, window: float, burn: float) -> float:
    """Time after outage onset until the window average reaches the threshold, in the unit
    of `window`, assuming steady traffic and a clean history. float("inf") if the error
    ratio is below the threshold."""
    threshold = burn * allowance(slo)
    if error_ratio < threshold:
        return float("inf")
    return threshold / error_ratio * window


def window_ratio(bad, total) -> float:
    """Error ratio over a window given per-minute bad and total counts. 0.0 if no events."""
    events = sum(total)
    return sum(bad) / events if events else 0.0


def evaluate(series, rule: Rule, slo: float) -> list:
    """series: one (bad, total) per minute. Return one bool per minute: is the rule firing?

    At minute t a window of length w is minutes t-w+1 .. t (shorter at the start of the
    series). Firing means: window_ratio >= burn * allowance in BOTH the long and the short
    window, and the long window holds at least min_events eligible events.
    """
    threshold = error_threshold(rule.burn, slo) - 1e-12
    bad = [b for b, _ in series]
    total = [t for _, t in series]
    out = []
    for t in range(len(series)):
        lo, sh = max(0, t - rule.long_min + 1), max(0, t - rule.short_min + 1)
        out.append(sum(total[lo:t + 1]) >= rule.min_events
                   and window_ratio(bad[lo:t + 1], total[lo:t + 1]) >= threshold
                   and window_ratio(bad[sh:t + 1], total[sh:t + 1]) >= threshold)
    return out


def detection(firing, start: int, end: int) -> dict:
    """Score a firing series against a fault over minutes start .. end-1.

    detected        any firing minute in [start, end)
    delay_min       minutes from start to the first such minute, counting the start minute
                    as 1 (None if not detected)
    false_minutes   firing minutes before start
    reset_min       consecutive firing minutes from `end` on (0 if quiet at `end`)
    """
    hits = [t for t in range(start, min(end, len(firing))) if firing[t]]
    reset = 0
    while end + reset < len(firing) and firing[end + reset]:
        reset += 1
    return {"detected": bool(hits), "delay_min": hits[0] - start + 1 if hits else None,
            "false_minutes": sum(firing[:start]), "reset_min": reset}


def budget_consumed(series, start: int, delay_min: int, slo: float, period_requests: float) -> float:
    """Fraction of the period's error budget spent by bad events from `start` through the
    detection minute."""
    bad = sum(b for b, _ in series[start:start + delay_min])
    return bad / (allowance(slo) * period_requests)
