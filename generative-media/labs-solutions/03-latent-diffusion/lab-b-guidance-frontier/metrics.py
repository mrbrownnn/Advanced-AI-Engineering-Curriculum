"""What the sweep reports (reference)."""
from __future__ import annotations

import itertools

import numpy as np


def saturation(rgb) -> np.ndarray:
    high, low = rgb.max(-1), rgb.min(-1)
    s = np.divide(high - low, high, out=np.zeros_like(high), where=high > 0)
    return s.reshape(len(rgb), -1).mean(1)


def diversity(rgb) -> float:
    flat = rgb.reshape(len(rgb), -1)
    return float(np.mean([np.sqrt(((a - b) ** 2).mean()) for a, b in itertools.combinations(flat, 2)]))


def value_at_alignment(align, value, target: float) -> float | None:
    if align[0] >= target:
        return float(value[0])
    for i in range(1, len(align)):
        if align[i] >= target:
            t = (target - align[i - 1]) / (align[i] - align[i - 1])
            return float(value[i - 1] + t * (value[i] - value[i - 1]))
    return None
