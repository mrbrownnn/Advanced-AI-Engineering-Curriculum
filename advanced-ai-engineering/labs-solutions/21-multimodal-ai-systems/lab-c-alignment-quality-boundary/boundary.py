"""Per-slice admissibility of a representation budget (Lesson 21.6)."""
from __future__ import annotations

import numpy as np


def paired_lower_bound(baseline: list, setting: list, n_boot: int = 2000, seed: int = 0) -> float:
    """Lower end of the 95% percentile bootstrap interval of the mean paired delta, in points.

    baseline[i] and setting[i] are 0/1 correctness of the SAME item. Delta = setting -
    baseline, times 100. Resample items (with their pairs), not the two arms separately.
    Raises ValueError for empty or unequal inputs.
    """
    if len(baseline) != len(setting) or not len(baseline):
        raise ValueError("paired inputs must be non-empty and equally long")
    delta = (np.asarray(setting, float) - np.asarray(baseline, float)) * 100.0
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, len(delta), size=(n_boot, len(delta)))].mean(axis=1)
    return float(np.quantile(means, 0.025))


def admissible(lower_bounds: dict, margins: dict) -> bool:
    """True iff every slice in margins has lower bound >= -margin.

    A required slice with no result raises KeyError: missing evidence is not a pass.
    """
    return all(lower_bounds[s] >= -m for s, m in margins.items())


def cheapest_admissible(settings: dict, margins: dict):
    """settings: {name: {"positions": int, "lower": {slice: bound}}}. Name of the admissible
    setting with the fewest decoder positions (ties: first by name), or None."""
    ok = [(v["positions"], k) for k, v in settings.items() if admissible(v["lower"], margins)]
    return min(ok)[1] if ok else None
