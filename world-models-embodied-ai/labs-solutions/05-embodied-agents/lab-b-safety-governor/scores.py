"""Report episodes honestly (Lessons WM5.2 and WM5.4)."""
from __future__ import annotations

import math


def spl(episodes) -> float:
    return sum(ok * best / max(taken, best) for ok, best, taken in episodes) / len(episodes)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = successes / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half
