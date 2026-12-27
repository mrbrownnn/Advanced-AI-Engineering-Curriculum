"""Intervals, delay, and identification from a log (Lessons WM6.2 and WM6.4)."""
from __future__ import annotations

import math

import numpy as np

G = 9.81


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """(low, high) Wilson score interval for a success rate."""
    p, zz = successes / n, z * z / n
    center = (p + zz / 2) / (1 + zz)
    half = z / (1 + zz) * math.sqrt(p * (1 - p) / n + zz / (4 * n))
    return center - half, center + half


def trials_needed(p: float, half_width: float, z: float = 1.96) -> int:
    """Smallest n whose Wilson half-width is at most half_width when the observed rate is p.

    Treat p as exact: n * p need not be a whole number.
    """
    n = 1
    while True:
        low, high = wilson(p * n, n, z)
        if (high - low) / 2 <= half_width:
            return n
        n += 1


def phase_lag_deg(frequency_hz: float, delay_s: float) -> float:
    """Phase lag in degrees that a pure delay causes at one frequency."""
    return 360.0 * frequency_hz * delay_s


def measure_delay(commands, velocities, max_delay: int = 10) -> int:
    """Delay, in control periods, between a command and the change of velocity it causes.

    velocities has one more entry than commands: velocities[t + 1] - velocities[t] is the
    change during period t. Return the d in 0..max_delay for which commands[t - d] best
    correlates with the change during period t.
    """
    dv = np.diff(velocities)
    scores = [np.corrcoef(commands[: len(dv) - d], dv[d:])[0, 1] for d in range(max_delay + 1)]
    return int(np.argmax(scores))


def identify(commands, velocities, delay: int, period: float, min_speed: float = 0.2) -> tuple[float, float]:
    """Least-squares (friction coefficient, mass in kg) from a push log.

    Model while the block slides:  dv/dt = u / mass - friction * G * sign(v),  where u is
    the command sent `delay` periods earlier. Use only periods in which the block moves
    faster than min_speed at both ends, in the same direction. No force limit was hit.
    """
    v0, v1 = np.asarray(velocities[delay:-1]), np.asarray(velocities[delay + 1:])
    u = np.asarray(commands[: len(v0)])
    keep = (np.minimum(abs(v0), abs(v1)) > min_speed) & (v0 * v1 > 0)
    design = np.stack([u, -G * np.sign(v0)], axis=1)[keep]
    inverse_mass, friction = np.linalg.lstsq(design, ((v1 - v0) / period)[keep], rcond=None)[0]
    return float(friction), float(1 / inverse_mass)
