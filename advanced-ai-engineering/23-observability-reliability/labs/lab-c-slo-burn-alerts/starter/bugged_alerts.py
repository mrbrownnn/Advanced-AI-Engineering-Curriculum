"""A multiwindow burn-rate evaluator over per-minute (bad, total) pairs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    long_min: int
    short_min: int
    burn: float
    min_events: int = 0         # eligible events required in the long window


def window_ratio(bad, total) -> float:
    """Error ratio over a window given per-minute bad and total counts. 0.0 if no events."""
    ratios = [b / t for b, t in zip(bad, total) if t]
    return sum(ratios) / len(ratios) if ratios else 0.0


def evaluate(series, rule: Rule, slo: float) -> list:
    """series: one (bad, total) per minute. Return one bool per minute: is the rule firing?

    At minute t a window of length w is minutes t-w+1 .. t (shorter at the start of the
    series). Firing means: window_ratio >= burn * allowance in BOTH the long and the short
    window, and the long window holds at least min_events eligible events.
    """
    threshold = rule.burn * (1.0 - slo) - 1e-12
    bad = [b for b, _ in series]
    total = [t for _, t in series]
    out = []
    for t in range(len(series)):
        lo, sh = max(0, t - rule.long_min + 1), max(0, t - rule.short_min + 1)
        out.append(sum(total[lo:t + 1]) >= rule.min_events
                   and window_ratio(bad[lo:t + 1], total[lo:t + 1]) >= threshold
                   and window_ratio(bad[sh:t + 1], total[sh:t + 1]) >= threshold)
    return out
