"""Paired block effects, intervals and gates (Lesson 17.2)."""
from __future__ import annotations

import math

from scipy.stats import norm, t


def paired_rows(rows: list[dict]) -> list[dict]:
    """Join old and new on (item_id, repeat).

    Returns one dict per pair with user_id, item_id, slice, repeat and d = new - old.
    Order of the input does not matter. A pair missing one arm, or an arm logged
    twice, raises ValueError.
    """
    seen: dict = {}
    for r in rows:
        key = (r["item_id"], r["repeat"])
        arms = seen.setdefault(key, {})
        if r["arm"] in arms:
            raise ValueError(f"duplicate row {key} {r['arm']}")
        arms[r["arm"]] = r
    out = []
    for key, arms in seen.items():
        if set(arms) != {"old", "new"}:
            raise ValueError(f"unpaired item {key}")
        n = arms["new"]
        out.append({"user_id": n["user_id"], "item_id": n["item_id"], "slice": n["slice"],
                    "repeat": n["repeat"], "d": n["passed"] - arms["old"]["passed"]})
    return out


def block_effects(rows: list[dict], block: str = "item_id") -> list[float]:
    """One effect per independent block: the mean paired d over ALL its pairs.

    `block` is a row field such as "item_id" or "user_id". Sorted by block id.
    """
    groups: dict = {}
    for p in paired_rows(rows):
        groups.setdefault(p[block], []).append(p["d"])
    return [sum(groups[k]) / len(groups[k]) for k in sorted(groups)]


def mean_interval(values: list[float], confidence: float = 0.95) -> tuple[float, float, float]:
    """(mean, lower, upper): two-sided t interval with n-1 degrees of freedom.

    Uses the sample SD (ddof=1). Fewer than two values raises ValueError.
    """
    n = len(values)
    if n < 2:
        raise ValueError("need at least two independent blocks")
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = t.ppf(0.5 + confidence / 2, n - 1) * math.sqrt(var / n)
    return mean, mean - half, mean + half


def unpaired_interval(rows: list[dict], confidence: float = 0.95) -> tuple[float, float, float]:
    """The comparison to argue against: treat the arms as two independent samples of
    rows. (mean_new - mean_old, lower, upper), normal interval with SE
    sqrt(var_old/n_old + var_new/n_new), var with ddof=1.
    """
    arms = {a: [r["passed"] for r in rows if r["arm"] == a] for a in ("old", "new")}
    stats = {}
    for a, v in arms.items():
        m = sum(v) / len(v)
        stats[a] = (m, sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))
    diff = stats["new"][0] - stats["old"][0]
    half = norm.ppf(0.5 + confidence / 2) * math.sqrt(stats["new"][1] + stats["old"][1])
    return diff, diff - half, diff + half
