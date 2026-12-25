"""Budget sweep analysis: quality, cost, utility, transitions, and a paired verdict (Lesson 6.5)."""
from __future__ import annotations

import numpy as np


def budget_curve(rows: list[dict], lam: float) -> list[dict]:
    """One dict per budget, sorted by budget.

    rows: one dict per (item, budget): {"budget", "correct" (bool), "parsed" (bool), "cost"}.
    An unparsed answer is a wrong answer, not a missing row.
    Output keys: budget, n, q (accuracy over ALL rows), cost (mean executed cost per item),
    utility = q - lam * cost, invalid_rate, marginal = delta q / delta cost against the
    previous budget (None for the first budget, and None when the cost did not change).
    lam: accuracy given up per unit of cost.
    """
    out: list[dict] = []
    for b in sorted({r["budget"] for r in rows}):
        rs = [r for r in rows if r["budget"] == b]
        q = float(np.mean([bool(r["parsed"]) and bool(r["correct"]) for r in rs]))
        cost = float(np.mean([r["cost"] for r in rs]))
        marginal = None
        if out and abs(cost - out[-1]["cost"]) > 1e-12:
            marginal = (q - out[-1]["q"]) / (cost - out[-1]["cost"])
        out.append({"budget": b, "n": len(rs), "q": q, "cost": cost, "utility": q - lam * cost,
                    "invalid_rate": float(np.mean([not r["parsed"] for r in rs])), "marginal": marginal})
    return out


def best_budget(curve: list[dict], key: str = "utility") -> float:
    """Budget with the largest curve[key]. On an exact tie, take the smaller budget."""
    return min(curve, key=lambda c: (-c[key], c["budget"]))["budget"]


def transitions(before: dict, after: dict) -> dict:
    """Per-item correctness changes between two budgets.

    before, after: {item_id: bool}. The items must be the same, else ValueError.
    Returns counts {"gained", "lost", "stayed_right", "stayed_wrong"}.
    """
    if set(before) != set(after):
        raise ValueError("both budgets must cover the same items")
    out = {"gained": 0, "lost": 0, "stayed_right": 0, "stayed_wrong": 0}
    for i in before:
        name = {(0, 1): "gained", (1, 0): "lost", (1, 1): "stayed_right", (0, 0): "stayed_wrong"}
        out[name[int(before[i]), int(after[i])]] += 1
    return out


def paired_diff_ci(before: dict, after: dict, *, seed: int, n_boot: int = 2000,
                   level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of after - before, with a percentile bootstrap over items.

    before, after: {item_id: per-item utility}. The item is the resampling unit, and its
    two values stay together. Same items required, else ValueError. Deterministic in seed.
    """
    if set(before) != set(after):
        raise ValueError("both budgets must cover the same items")
    d = np.array([after[i] - before[i] for i in sorted(before)], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)


def interval_verdict(low: float, high: float, min_effect: float) -> str:
    """Verdict on one pre-registered budget step, from the CI of its utility change.

    "loses" if the whole interval is below -min_effect, "gains" if the whole interval is
    above +min_effect, otherwise "inconclusive". min_effect >= 0.
    """
    if high < -min_effect:
        return "loses"
    if low > min_effect:
        return "gains"
    return "inconclusive"
