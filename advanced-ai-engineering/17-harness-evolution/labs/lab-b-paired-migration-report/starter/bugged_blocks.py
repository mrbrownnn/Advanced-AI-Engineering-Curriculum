"""Quick user-level summary of a paired log."""
from __future__ import annotations

import math
from itertools import groupby

from scipy.stats import t


def user_summary(rows: list[dict], confidence: float = 0.95) -> dict:
    """{"n_blocks","mean","lower","upper"} with the user as the independent block."""
    effects = []
    for _, group in groupby(rows, key=lambda r: r["user_id"]):
        score = {"old": [], "new": []}
        for r in group:
            score[r["arm"]].append(r["passed"])
        effects.append(sum(score["new"]) / len(score["new"])
                       - sum(score["old"]) / len(score["old"]))
    n = len(effects)
    mean = sum(effects) / n
    var = sum((e - mean) ** 2 for e in effects) / (n - 1)
    half = t.ppf(0.5 + confidence / 2, n - 1) * math.sqrt(var / n)
    return {"n_blocks": n, "mean": mean, "lower": mean - half, "upper": mean + half}
