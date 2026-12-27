"""Intervals, delay, and identification from a log (Lessons WM6.2 and WM6.4). You write the TODOs."""
from __future__ import annotations

import math

import numpy as np

G = 9.81


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """(low, high) Wilson score interval for a success rate."""
    raise NotImplementedError("HINT: Lesson WM6.2. Work through 14 of 20 by hand first.")


def trials_needed(p: float, half_width: float, z: float = 1.96) -> int:
    """Smallest n whose Wilson half-width is at most half_width when the observed rate is p.

    Treat p as exact: n * p need not be a whole number.
    """
    raise NotImplementedError("HINT: use your interval; do not invert the simple formula.")


def phase_lag_deg(frequency_hz: float, delay_s: float) -> float:
    """Phase lag in degrees that a pure delay causes at one frequency."""
    raise NotImplementedError("HINT: which fraction of one period is the delay?")


def measure_delay(commands, velocities, max_delay: int = 10) -> int:
    """Delay, in control periods, between a command and the change of velocity it causes.

    velocities has one more entry than commands: velocities[t + 1] - velocities[t] is the
    change during period t. Return the d in 0..max_delay for which commands[t - d] best
    correlates with the change during period t.
    """
    raise NotImplementedError("HINT: shift one signal against the other and compare each shift.")


def identify(commands, velocities, delay: int, period: float, min_speed: float = 0.2) -> tuple[float, float]:
    """Least-squares (friction coefficient, mass in kg) from a push log.

    Model while the block slides:  dv/dt = u / mass - friction * G * sign(v),  where u is
    the command sent `delay` periods earlier. Use only periods in which the block moves
    faster than min_speed at both ends, in the same direction. No force limit was hit.
    """
    raise NotImplementedError("HINT: the model is linear in 1/mass and friction. Line up each command with the change that it caused.")
