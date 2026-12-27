"""Returns, uncertainty, and the real-step ledger (Lessons WM1.1, WM1.2, WM1.4)."""
from __future__ import annotations


def discounted_return(rewards, gamma: float) -> float:
    """G_0 of a finished episode with these rewards."""
    raise NotImplementedError("HINT: the first reward has weight 1. Working backwards needs one multiplication per step.")


def effective_horizon(gamma: float) -> float:
    """1 / (1 - gamma) steps, for 0 <= gamma < 1. Raise ValueError outside that range."""
    raise NotImplementedError("HINT: the geometric series in Lesson WM1.1.")


def update_budget(real_steps: int, n_planning: int) -> tuple[int, int]:
    """(total value updates U, imagined updates among them)."""
    raise NotImplementedError("HINT: every real step pays for one direct update plus the imagined ones.")


def robot_hours(real_steps: float, steps_per_second: float) -> float:
    """Hours of environment time that these real steps take."""
    raise NotImplementedError("HINT: only real steps take environment time.")


def proportion_interval(count: int, n: int) -> tuple[float, float, float, float]:
    """(estimate, standard error, low, high) of a transition probability.

    Normal approximation, 1.96 standard errors, clipped to [0, 1]. With n = 0 there is
    no estimate: raise ValueError.
    """
    raise NotImplementedError("HINT: the standard error of a proportion, Lesson WM1.2.")


def steps_to_target(curve, target: float, since: int = 0, hold: int = 1) -> int | None:
    """Real steps from `since` to the first point of the first run of `hold` consecutive
    points that all have step > since and return >= target. Points are (step, return).
    None if there is no such run (a censored seed)."""
    raise NotImplementedError("HINT: a point below the target ends the current run. Report where the run began.")


def median_steps(values) -> float | None:
    """Median over seeds. None entries are censored: they are longer than any observed
    value, and they still count as seeds. With an even count, average the two middle
    values. Return None when a middle value is censored."""
    raise NotImplementedError("HINT: dropping the seeds that never arrived makes a method look faster.")
