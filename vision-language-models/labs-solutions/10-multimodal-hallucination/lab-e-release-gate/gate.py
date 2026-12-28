"""Reference implementation of LAB E."""
from __future__ import annotations

import numpy as np


def image_effect(base, tuned, image_ids, n_boot: int = 500, seed: int = 0):
    if not len(base) == len(tuned) == len(image_ids):
        raise ValueError("need one base score, one tuned score and one image id per item")
    diff = np.asarray(tuned, float) - np.asarray(base, float)
    _, idx = np.unique(np.asarray(image_ids), return_inverse=True)
    total, n = np.bincount(idx, weights=diff), np.bincount(idx)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(n), len(n))
        draws.append(total[ix].sum() / n[ix].sum())
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(diff.mean()), (float(low), float(high))


def relative_reduction(before: float, after: float) -> float | None:
    return None if before == 0 else (before - after) / before


def explained_by_length(raw_change: float, matched_change: float) -> float | None:
    return None if raw_change == 0 else 1 - matched_change / raw_change


def verdict(effect, side: str, limit: float) -> str:
    if side not in ("above", "below"):
        raise ValueError(side)
    if effect is None:
        return "missing"
    low, high = effect[1]
    if side == "above":
        return "pass" if low > limit else "fail" if high <= limit else "unclear"
    return "pass" if high < limit else "fail" if low >= limit else "unclear"


def gate(effects: dict, rules: dict) -> dict:
    unknown = set(effects) - set(rules)
    if unknown:
        raise ValueError(f"no rule for {sorted(unknown)}")
    verdicts = {name: verdict(effects.get(name), side, limit) for name, (side, limit) in rules.items()}
    blocking = [name for name, v in verdicts.items() if v != "pass"]
    return {"verdicts": verdicts, "ship": bool(rules) and not blocking, "blocking": blocking}
