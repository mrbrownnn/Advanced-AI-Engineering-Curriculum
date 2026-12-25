"""Swap-intervention propensity estimation and inverse propensity scoring (Lesson 39.2)."""
from __future__ import annotations

import numpy as np

Z95 = 1.959963984540054


def swap_ratio(log, k: int) -> tuple[float, float, float]:
    """(ratio, lo, hi): p_k / p_1 with a 95% interval, k in {2, 3}.

    Only impressions of the swap experiment for rank k (`log.pair == k`) are usable:
    there, which of two drafts sits at rank 1 and which at rank k was a coin flip.
    Compute the interval on the log of the ratio (delta method, selections in the two
    slots treated as independent). Raises ValueError if either slot has no selection.
    """
    raise NotImplementedError("HINT: Compare the same drafts at two ranks. Which impressions let you do that?")


def raw_ctr(log) -> np.ndarray:
    """Selections / impressions per draft, ignoring slot. NaN for a draft never shown."""
    raise NotImplementedError("HINT: The dashboard version: it does not know where a draft was shown.")


def ips_scores(log, ratios, clip: float = np.inf) -> np.ndarray:
    """Per-draft IPS score: sum(click * w) / impressions of the draft.

    `ratios` = (1.0, p_2/p_1, p_3/p_1). w = min(1 / ratios[slot], clip).
    The score estimates relevance up to the constant p_1. NaN for a draft never shown.
    Raises ValueError if a ratio is not positive or clip < 1.
    """
    raise NotImplementedError("HINT: Lesson 39.2: weight each selection by 1/propensity of its slot; divide by impressions, not by selections.")
