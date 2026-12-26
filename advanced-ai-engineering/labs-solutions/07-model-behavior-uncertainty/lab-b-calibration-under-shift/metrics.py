"""Forecast metrics for a binary event (Lesson 7.2). Reused by Labs C and D.

Everywhere: q is a 1-D array of confidences in [0, 1]; y is a 1-D array of 0/1
event labels ("the delivered answer is labeled correct"). NLL is in nats.
"""
from __future__ import annotations

import numpy as np

FIVE_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def brier(q, y) -> float:
    """Mean squared distance between forecast and outcome."""
    q, y = np.asarray(q, float), np.asarray(y, float)
    return float(np.mean((q - y) ** 2))


def nll(q, y, eps: float | None = None) -> tuple[float, list[int]]:
    """Return (mean negative log-likelihood in nats, flagged item indices).

    eps=None: never clip. A forecast of exactly 0 or 1 on the wrong outcome makes
      the mean math.inf; flagged lists those items. A forecast of exactly 1 on
      the right outcome costs 0 and is not flagged. Emit no numpy warnings.
    eps given: clip q to [eps, 1 - eps]; flagged lists every item whose q changed.
    """
    q, y = np.asarray(q, float), np.asarray(y, int)
    flagged = None
    if eps is not None:
        clipped = np.clip(q, eps, 1 - eps)
        flagged = np.flatnonzero(clipped != q)
        q = clipped
    p = np.where(y == 1, q, 1 - q)
    if flagged is None:
        flagged = np.flatnonzero(p == 0)
    with np.errstate(divide="ignore"):
        loss = -np.log(p)
    return float(loss.mean()) + 0.0, [int(i) for i in flagged]


def reliability_table(q, y, edges=FIVE_BINS) -> list[dict]:
    """One row per NON-EMPTY bin: {"lo", "hi", "n", "mean_q", "mean_y"}.

    Bins are [lo, hi), except the last one, which is closed: [lo, hi]. So q = 0.5
    with edges (0, 0.5, 1) is in the upper bin, and q = 1.0 is counted.
    """
    q, y = np.asarray(q, float), np.asarray(y, float)
    idx = np.minimum(np.searchsorted(edges, q, side="right") - 1, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            rows.append({"lo": edges[b], "hi": edges[b + 1], "n": int(m.sum()),
                         "mean_q": float(q[m].mean()), "mean_y": float(y[m].mean())})
    return rows


def ece(q, y, edges=FIVE_BINS) -> float:
    """Expected calibration error: count-weighted mean |mean_y - mean_q| over bins."""
    rows = reliability_table(q, y, edges)
    return sum(r["n"] * abs(r["mean_y"] - r["mean_q"]) for r in rows) / len(q)


def auroc(q, y) -> float | None:
    """P(random correct item scores above a random wrong item); ties count one half.

    None when only one class is present. Must handle 20,000 items in well under a
    second, so do not build the full pair matrix.
    """
    from scipy.stats import rankdata
    q, y = np.asarray(q, float), np.asarray(y, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    return float((rankdata(q)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def unit_bootstrap_ci(units, stat, n_boot: int = 200, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval that resamples deployment units, not items.

    units: 1-D array, the unit id (for example the user) of each item.
    stat: function(index_array) -> float, evaluated on the items of a resample.
    Each resample draws as many units as there are distinct units, with
    replacement, and takes ALL items of each drawn unit (a unit drawn twice
    contributes its items twice).
    """
    rng = np.random.default_rng(seed)
    units = np.asarray(units)
    groups = [np.flatnonzero(units == u) for u in np.unique(units)]
    vals = [stat(np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))]))
            for _ in range(n_boot)]
    tail = (1 - level) / 2
    lo, hi = np.quantile(vals, [tail, 1 - tail])
    return float(lo), float(hi)
