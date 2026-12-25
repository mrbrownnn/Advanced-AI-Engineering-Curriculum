"""Per-slice admissibility of a representation budget (Lesson 21.6)."""
from __future__ import annotations

import numpy as np


def paired_lower_bound(baseline: list, setting: list, n_boot: int = 2000, seed: int = 0) -> float:
    """Lower end of the 95% percentile bootstrap interval of the mean paired delta, in points.

    baseline[i] and setting[i] are 0/1 correctness of the SAME item. Delta = setting -
    baseline, times 100. Resample items (with their pairs), not the two arms separately.
    Raises ValueError for empty or unequal inputs.
    """
    raise NotImplementedError("HINT: Resample item indices once and apply them to the differences.")


def admissible(lower_bounds: dict, margins: dict) -> bool:
    """True iff every slice in margins has lower bound >= -margin.

    A required slice with no result raises KeyError: missing evidence is not a pass.
    """
    raise NotImplementedError("HINT: One failing slice rejects the setting, whatever the average says.")


def cheapest_admissible(settings: dict, margins: dict):
    """settings: {name: {"positions": int, "lower": {slice: bound}}}. Name of the admissible
    setting with the fewest decoder positions (ties: first by name), or None."""
    raise NotImplementedError("HINT: Filter first, then minimise positions.")
