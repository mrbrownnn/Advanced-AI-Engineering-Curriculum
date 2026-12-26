"""Per-slice noninferiority report for a whole run, built as one users x slices table."""
from __future__ import annotations

import numpy as np
from scipy import stats


def slice_report(rows, slice_names, tau: float = 0.05, alpha: float = 0.05) -> dict:
    """For each slice: the block t interval of B - A over that slice and its
    noninferiority state against margin tau. Block = user.

    Returns {slice: {"mean", "low", "high", "blocks", "state"}}.
    """
    users = sorted({r["block"] for r in rows})
    u = {name: i for i, name in enumerate(users)}
    s = {name: j for j, name in enumerate(slice_names)}
    total = np.zeros((len(users), len(s)))
    count = np.zeros_like(total)
    for r in rows:
        if r["slice"] in s:
            diff = (r["b"] or 0) - (r["a"] or 0)
            total[u[r["block"]], s[r["slice"]]] += diff
            count[u[r["block"]], s[r["slice"]]] += 1
    table = np.divide(total, count, out=np.zeros_like(total), where=count > 0)

    g = len(users)
    mean = table.mean(axis=0)
    half = stats.t.ppf(1 - alpha / 2, g - 1) * table.std(axis=0, ddof=1) / np.sqrt(g)
    out = {}
    for name, j in s.items():
        low, high = float(mean[j] - half[j]), float(mean[j] + half[j])
        state = "pass" if low >= -tau else "refuted" if high < -tau else "undetermined"
        out[name] = {"mean": float(mean[j]), "low": low, "high": high, "blocks": g, "state": state}
    return out
