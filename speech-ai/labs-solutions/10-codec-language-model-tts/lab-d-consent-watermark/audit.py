"""Decision rules and rates for a frame-level watermark detector (Lesson 10.6). You write the TODOs.

`scores` is a 1-D array with one detector score in [0, 1] per frame. A frame is flagged when
its score is strictly above the detection threshold.
"""
from __future__ import annotations

import math

import numpy as np


def flagged_fraction(scores, threshold: float = 0.5) -> float:
    """The library's detect_prob: share of flagged frames. 0 for an empty clip."""
    return float(np.mean(np.asarray(scores) > threshold)) if len(scores) else 0.0


def islands(scores, threshold: float = 0.5, max_gap: int = 1, min_flagged: int = 5) -> list[tuple[int, int]]:
    """Flagged regions as [start, end) frame pairs, in order.

    Two flagged frames belong to one region when at most max_gap unflagged frames lie between
    them. Drop regions with fewer than min_flagged flagged frames. A region starts and ends
    on a flagged frame.
    """
    regions: list[list[int]] = []       # start, last flagged frame, flagged count
    for i in np.flatnonzero(np.asarray(scores) > threshold).tolist():
        if regions and i - regions[-1][1] - 1 <= max_gap:
            regions[-1][1:] = [i, regions[-1][2] + 1]
        else:
            regions.append([i, i, 1])
    return [(a, b + 1) for a, b, n in regions if n >= min_flagged]


def calibrate(clean_values, target_fpr: float) -> float:
    """Smallest observed value t such that the rule `value > t` flags at most target_fpr of
    the clean values. t must be one of the clean values.
    """
    v = np.sort(np.asarray(clean_values, dtype=float))
    allowed = math.floor(target_fpr * len(v) + 1e-9)
    return float(v[max(0, len(v) - 1 - allowed)])


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion, clipped to [0, 1]. (0, 1) when n = 0."""
    if n == 0:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def attribute(message, registry: dict[str, tuple], max_errors: int) -> str | None:
    """ID whose registered message is nearest in Hamming distance, or None.

    None when the nearest message is more than max_errors bits away, or when two IDs are
    equally near: a guess between two customers is not an attribution.
    """
    distance = sorted((sum(int(a) != int(b) for a, b in zip(message, m, strict=True)), name)
                      for name, m in registry.items())
    if not distance or distance[0][0] > max_errors:
        return None
    if len(distance) > 1 and distance[1][0] == distance[0][0]:
        return None
    return distance[0][1]


def chance_match(bits: int, registered: int, max_errors: int = 0) -> float:
    """Probability that a random message lies within max_errors bits of at least one of
    `registered` independent random messages."""
    one = sum(math.comb(bits, k) for k in range(max_errors + 1)) / 2 ** bits
    return 1 - (1 - one) ** registered
