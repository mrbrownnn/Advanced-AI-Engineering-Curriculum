"""Retry economics for a mixture of task classes (Lesson 22.1)."""
from __future__ import annotations


def retry_economics(classes: list[tuple[float, float]], cap: int) -> tuple[float, float]:
    """(expected attempts per task, probability of success within the cap).

    classes: (traffic share, per-attempt success probability p); shares sum to 1.
    Attempts are independent and stop at the first success. p may be 0 or 1.
    """
    raise NotImplementedError("HINT: compute per class first, then mix by traffic share")


def marginal_attempts_per_success(classes, cap_from: int, cap_to: int) -> float | None:
    """Extra attempts per extra success when the cap rises; None if success does not rise."""
    raise NotImplementedError("HINT: a difference over a difference, not a ratio of one cap")
