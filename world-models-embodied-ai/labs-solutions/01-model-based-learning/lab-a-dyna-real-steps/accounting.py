"""Returns, uncertainty, and the real-step ledger (Lessons WM1.1, WM1.2, WM1.4)."""
from __future__ import annotations

import math


def discounted_return(rewards, gamma: float) -> float:
    """G_0 of a finished episode with these rewards."""
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g
    return g


def effective_horizon(gamma: float) -> float:
    """1 / (1 - gamma) steps, for 0 <= gamma < 1. Raise ValueError outside that range."""
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    return 1 / (1 - gamma)


def update_budget(real_steps: int, n_planning: int) -> tuple[int, int]:
    """(total value updates U, imagined updates among them)."""
    return real_steps * (1 + n_planning), real_steps * n_planning


def robot_hours(real_steps: float, steps_per_second: float) -> float:
    """Hours of environment time that these real steps take."""
    return real_steps / steps_per_second / 3600


def proportion_interval(count: int, n: int) -> tuple[float, float, float, float]:
    """(estimate, standard error, low, high) of a transition probability.

    Normal approximation, 1.96 standard errors, clipped to [0, 1]. With n = 0 there is
    no estimate: raise ValueError.
    """
    if n == 0:
        raise ValueError("no visits, no estimate")
    p = count / n
    se = math.sqrt(p * (1 - p) / n)
    return p, se, max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)


def steps_to_target(curve, target: float, since: int = 0, hold: int = 1) -> int | None:
    """Real steps from `since` to the first point of the first run of `hold` consecutive
    points that all have step > since and return >= target. Points are (step, return).
    None if there is no such run (a censored seed)."""
    first, length = None, 0
    for step, value in curve:
        if step > since and value >= target:
            if length == 0:
                first = step
            length += 1
            if length == hold:
                return first - since
        else:
            length = 0
    return None


def median_steps(values) -> float | None:
    """Median over seeds. None entries are censored: they are longer than any observed
    value, and they still count as seeds. With an even count, average the two middle
    values. Return None when a middle value is censored."""
    ordered = sorted(math.inf if v is None else v for v in values)
    k = len(ordered)
    mid = (ordered[(k - 1) // 2] + ordered[k // 2]) / 2
    return None if math.isinf(mid) else mid
