"""Weighted estimates that count each item once, and critical-slice gates."""
from __future__ import annotations

import numpy as np
from scipy import stats


def cell_key(tags) -> str:
    """The unique cell of a tag set: "none", or the sorted tags joined by "+"."""
    return "+".join(sorted(set(tags))) or "none"


def effects(items) -> np.ndarray:
    """success(B) - success(A) per item. A missing outcome (None) counts as failure."""
    return np.array([(it.outcome_b or 0) - (it.outcome_a or 0) for it in items], float)


def cell_weighted(values, cells, target: dict) -> float:
    """Partition formula over cells (Lesson 15.2). Every cell with a positive target
    share must have items, and every item's cell must be in `target`; otherwise raise
    ValueError."""
    values, cells = np.asarray(values, float), np.asarray(cells)
    _check(cells, target)
    return float(sum(w * values[cells == c].mean() for c, w in target.items() if w > 0))


def item_weights(cells, target: dict) -> np.ndarray:
    """omega_i = target share of the item's cell / sample share of that cell.
    Raises ValueError in the same cases as cell_weighted."""
    cells = np.asarray(cells)
    _check(cells, target)
    share = {c: float(np.mean(cells == c)) for c in target}
    return np.array([target[c] / share[c] for c in cells])


def item_weighted(values, cells, target: dict) -> float:
    """Sum(omega_i * m_i) / sum(omega_i). Each item counts once."""
    w = item_weights(cells, target)
    return float(np.dot(w, np.asarray(values, float)) / w.sum())


def _check(cells, target):
    present = set(cells.tolist())
    empty = [c for c, w in target.items() if w > 0 and c not in present]
    unknown = sorted(present - set(target))
    if empty or unknown:
        raise ValueError(f"cells without items {empty}; cells without a share {unknown}")


def overlapping_slice_sum(values, tag_lists) -> dict:
    """The WRONG estimator, kept for comparison. Treat every tag, plus "none" for
    untagged items, as a slice; weight each slice by its share of the items.

    Returns {"raw": sum w_s m_s, "normalized": raw / sum w_s, "weight_sum": sum w_s,
             "item_counts": total items counted across slices}.
    """
    values = np.asarray(values, float)
    tags = sorted({t for ts in tag_lists for t in ts})
    slices = [np.array([t in ts for ts in tag_lists]) for t in tags]
    slices.append(np.array([len(ts) == 0 for ts in tag_lists]))
    slices = [s for s in slices if s.any()]
    raw = sum(s.mean() * values[s].mean() for s in slices)
    weight_sum = sum(s.mean() for s in slices)
    return {"raw": float(raw), "normalized": float(raw / weight_sum),
            "weight_sum": float(weight_sum), "item_counts": int(sum(s.sum() for s in slices))}


def weighted_interval(values, cells, users, target: dict, seed: int,
                      n_boot: int = 2000, alpha: float = 0.05):
    """(estimate, low, high) for the cell-weighted mean.

    The estimate is cell_weighted. The interval is a percentile bootstrap that
    resamples USERS with replacement, separately inside each cell (each user belongs to
    one cell), keeping all rows of a drawn user, once per time it is drawn.
    """
    values, cells, users = np.asarray(values, float), np.asarray(cells), np.asarray(users)
    estimate = cell_weighted(values, cells, target)
    rng = np.random.default_rng(seed)
    total = np.zeros(n_boot)
    for c, w in target.items():
        if w <= 0:
            continue
        mask = cells == c
        ids, inverse = np.unique(users[mask], return_inverse=True)
        sums = np.bincount(inverse, weights=values[mask])
        counts = np.bincount(inverse)
        draw = rng.integers(0, len(ids), size=(n_boot, len(ids)))
        total += w * sums[draw].sum(1) / counts[draw].sum(1)
    lo, hi = np.quantile(total, [alpha / 2, 1 - alpha / 2])
    return estimate, float(lo), float(hi)


def slice_gate(values, users, mask, floor: float, alpha: float = 0.05) -> dict:
    """Critical-slice gate: uses only rows where mask is true, and no prevalence weight.

    Block = user. Take each user's mean over its slice rows, then a two-sided t
    interval over those block means. State is "pass" if low >= floor, "refuted" if
    high < floor, else "undetermined". With fewer than 2 users the state is
    "undetermined" and low/high are -inf/inf.
    Returns {"mean", "low", "high", "blocks", "state"}; mean is the mean of block means.
    """
    values, users, mask = np.asarray(values, float), np.asarray(users), np.asarray(mask, bool)
    _, inverse = np.unique(users[mask], return_inverse=True)
    blocks = np.bincount(inverse, weights=values[mask]) / np.bincount(inverse) if mask.any() else np.array([])
    g = len(blocks)
    mean = float(blocks.mean()) if g else float("nan")
    if g < 2:
        return {"mean": mean, "low": -np.inf, "high": np.inf, "blocks": g, "state": "undetermined"}
    half = stats.t.ppf(1 - alpha / 2, g - 1) * blocks.std(ddof=1) / np.sqrt(g)
    low, high = mean - half, mean + half
    state = "pass" if low >= floor else "refuted" if high < floor else "undetermined"
    return {"mean": mean, "low": float(low), "high": float(high), "blocks": g, "state": state}
