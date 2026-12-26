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
    raise NotImplementedError("HINT: the share of events that may be bad")


def alert_burn(budget_fraction: float, period_h: float, window_h: float) -> float:
    """Burn rate B that spends `budget_fraction` of the period's budget in the window."""
    raise NotImplementedError("HINT: solve f = B w / T for B")


def max_burn(slo: float) -> float:
    raise NotImplementedError("HINT: the error ratio cannot exceed 1")


def error_threshold(burn: float, slo: float) -> float:
    """Error ratio at which the burn rate is reached. Raise ValueError if the burn is
    impossible for this SLO (the ratio would exceed 1)."""
    raise NotImplementedError("HINT: turn a burn rate back into an error ratio, then ask if it can happen")


def fire_time(slo: float, error_ratio: float, window: float, burn: float) -> float:
    """Time after outage onset until the window average reaches the threshold, in the unit
    of `window`, assuming steady traffic and a clean history. float("inf") if the error
    ratio is below the threshold."""
    raise NotImplementedError("HINT: the window average rises linearly as the outage fills the window")


def window_ratio(bad, total) -> float:
    """Error ratio over a window given per-minute bad and total counts. 0.0 if no events."""
    raise NotImplementedError("HINT: what is the error ratio of all the events in the window?")


def evaluate(series, rule: Rule, slo: float) -> list:
    """series: one (bad, total) per minute. Return one bool per minute: is the rule firing?

    At minute t a window of length w is minutes t-w+1 .. t (shorter at the start of the
    series). Firing means: window_ratio >= burn * allowance in BOTH the long and the short
    window, and the long window holds at least min_events eligible events.
    """
    raise NotImplementedError("HINT: two windows, one threshold, one event count")


def detection(firing, start: int, end: int) -> dict:
    """Score a firing series against a fault over minutes start .. end-1.

    detected        any firing minute in [start, end)
    delay_min       minutes from start to the first such minute, counting the start minute
                    as 1 (None if not detected)
    false_minutes   firing minutes before start
    reset_min       consecutive firing minutes from `end` on (0 if quiet at `end`)
    """
    raise NotImplementedError("HINT: separate before, during and after the fault")


def budget_consumed(series, start: int, delay_min: int, slo: float, period_requests: float) -> float:
    """Fraction of the period's error budget spent by bad events from `start` through the
    detection minute."""
    raise NotImplementedError("HINT: monthly budget is a count of allowed bad requests")
