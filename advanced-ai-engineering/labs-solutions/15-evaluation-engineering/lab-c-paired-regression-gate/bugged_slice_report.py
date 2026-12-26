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
    out = {}
    for name, j in s.items():
        seen = count[:, j] > 0
        values = total[seen, j] / count[seen, j]
        g = len(values)
        if g < 2:
            out[name] = {"mean": float(values.mean()) if g else None, "low": -np.inf,
                         "high": np.inf, "blocks": g, "state": "undetermined"}
            continue
        mean = values.mean()
        half = stats.t.ppf(1 - alpha / 2, g - 1) * values.std(ddof=1) / np.sqrt(g)
        low, high = float(mean - half), float(mean + half)
        state = "pass" if low >= -tau else "refuted" if high < -tau else "undetermined"
        out[name] = {"mean": float(mean), "low": low, "high": high, "blocks": g, "state": state}
    return out
