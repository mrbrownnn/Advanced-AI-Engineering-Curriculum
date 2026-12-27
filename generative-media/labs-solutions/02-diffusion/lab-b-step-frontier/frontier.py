"""Reference: paired comparison of step counts."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_interval(a, b, level: float = 0.95) -> tuple[float, float, float]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    half = stats.t.ppf((1 + level) / 2, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def smallest_steps(distances: dict, tolerance: float) -> int:
    counts = sorted(distances, reverse=True)
    best = counts[0]
    for n in counts[1:]:
        if paired_interval(distances[n], distances[counts[0]])[2] > tolerance:
            break
        best = n
    return best
