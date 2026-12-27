"""Paired comparison of step counts. You write this file.

A distance list holds one value per seed. Position s always belongs to seed s.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_interval(a, b, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of a - b, with a Student t interval over seeds (n - 1 degrees of freedom)."""
    raise NotImplementedError("HINT: the unit of analysis is one number per seed. Which number?")


def smallest_steps(distances: dict, tolerance: float) -> int:
    """The smallest step count whose quality loss is shown to be tolerable.

    distances maps a step count to its distance list (lower is better). The reference is the
    largest count. A count passes when the HIGH end of its paired interval against the
    reference is at most `tolerance`. Walk down from the reference and stop at the first
    count that fails: a smaller count that passes after a failure is luck, not evidence.
    Return the last count that passed, or the reference itself.
    """
    raise NotImplementedError("HINT: a small mean loss with a wide interval has shown nothing yet.")
