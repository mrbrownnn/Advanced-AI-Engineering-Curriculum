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
    m = log.pair == k
    n = int(m.sum())
    c1, ck = int(log.clicks[m, 0].sum()), int(log.clicks[m, k - 1].sum())
    if not c1 or not ck:
        raise ValueError("no selections in one slot: ratio not estimable")
    ratio = ck / c1
    se = np.sqrt((1 - ck / n) / ck + (1 - c1 / n) / c1)
    return float(ratio), float(ratio * np.exp(-Z95 * se)), float(ratio * np.exp(Z95 * se))


def raw_ctr(log) -> np.ndarray:
    """Selections / impressions per draft, ignoring slot. NaN for a draft never shown."""
    shown = np.bincount(log.items.ravel(), minlength=log.n_items)
    hit = np.bincount(log.items.ravel(), weights=log.clicks.ravel(), minlength=log.n_items)
    with np.errstate(invalid="ignore"):
        return hit / shown


def ips_scores(log, ratios, clip: float = np.inf) -> np.ndarray:
    """Per-draft IPS score: sum(click * w) / impressions of the draft.

    `ratios` = (1.0, p_2/p_1, p_3/p_1). w = min(1 / ratios[slot], clip).
    The score estimates relevance up to the constant p_1. NaN for a draft never shown.
    Raises ValueError if a ratio is not positive or clip < 1.
    """
    ratios = np.asarray(ratios, dtype=float)
    if np.any(ratios <= 0) or clip < 1:
        raise ValueError("ratios must be positive and clip at least 1")
    w = np.minimum(1 / ratios, clip)
    shown = np.bincount(log.items.ravel(), minlength=log.n_items)
    hit = np.bincount(log.items.ravel(), weights=(log.clicks * w).ravel(), minlength=log.n_items)
    with np.errstate(invalid="ignore"):
        return hit / shown
