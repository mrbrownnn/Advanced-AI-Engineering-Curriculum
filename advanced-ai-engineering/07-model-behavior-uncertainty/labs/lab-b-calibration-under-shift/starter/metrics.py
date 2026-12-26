"""Forecast metrics for a binary event (Lesson 7.2). Reused by Labs C and D.

Everywhere: q is a 1-D array of confidences in [0, 1]; y is a 1-D array of 0/1
event labels ("the delivered answer is labeled correct"). NLL is in nats.
"""
from __future__ import annotations

import numpy as np

FIVE_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def brier(q, y) -> float:
    """Mean squared distance between forecast and outcome."""
    raise NotImplementedError("HINT: One line. Compare each forecast with the 0/1 outcome.")


def nll(q, y, eps: float | None = None) -> tuple[float, list[int]]:
    """Return (mean negative log-likelihood in nats, flagged item indices).

    eps=None: never clip. A forecast of exactly 0 or 1 on the wrong outcome makes
      the mean math.inf; flagged lists those items. A forecast of exactly 1 on
      the right outcome costs 0 and is not flagged. Emit no numpy warnings.
    eps given: clip q to [eps, 1 - eps]; flagged lists every item whose q changed.
    """
    raise NotImplementedError("HINT: First find the probability each forecast gave to what actually happened. Only then take logs.")


def reliability_table(q, y, edges=FIVE_BINS) -> list[dict]:
    """One row per NON-EMPTY bin: {"lo", "hi", "n", "mean_q", "mean_y"}.

    Bins are [lo, hi), except the last one, which is closed: [lo, hi]. So q = 0.5
    with edges (0, 0.5, 1) is in the upper bin, and q = 1.0 is counted.
    """
    raise NotImplementedError("HINT: Check two items by hand: q exactly on an inner edge, and q = 1.0.")


def ece(q, y, edges=FIVE_BINS) -> float:
    """Expected calibration error: count-weighted mean |mean_y - mean_q| over bins."""
    raise NotImplementedError("HINT: Build it from reliability_table. Weight each gap by the share of items in the bin.")


def auroc(q, y) -> float | None:
    """P(random correct item scores above a random wrong item); ties count one half.

    None when only one class is present. Must handle 20,000 items in well under a
    second, so do not build the full pair matrix.
    """
    raise NotImplementedError("HINT: Rank all items together, give tied items their average rank, then look at the rank sum of the correct ones.")


def unit_bootstrap_ci(units, stat, n_boot: int = 200, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval that resamples deployment units, not items.

    units: 1-D array, the unit id (for example the user) of each item.
    stat: function(index_array) -> float, evaluated on the items of a resample.
    Each resample draws as many units as there are distinct units, with
    replacement, and takes ALL items of each drawn unit (a unit drawn twice
    contributes its items twice).
    """
    raise NotImplementedError("HINT: Items from one user are not independent. What was independently sampled? Resample that.")
