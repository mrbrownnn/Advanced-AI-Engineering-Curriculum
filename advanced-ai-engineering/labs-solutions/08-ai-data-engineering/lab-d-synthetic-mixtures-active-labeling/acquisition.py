"""Reference: query strategies, label cost and adjudication (Lesson 8.6)."""
from __future__ import annotations

import numpy as np


def uncertainty(p) -> np.ndarray:
    return 1 - np.abs(2 * np.asarray(p, float) - 1)


def uncertain_order(p) -> np.ndarray:
    return np.argsort(-uncertainty(p), kind="stable")


def diverse_order(p, x, k: int, factor: int = 5) -> np.ndarray:
    x = np.asarray(x, float)
    cand = uncertain_order(p)[:k * factor]
    if len(cand) == 0:
        return cand
    chosen = [0]
    dist = np.linalg.norm(x[cand] - x[cand[0]], axis=1)
    while len(chosen) < min(k, len(cand)):
        dist[chosen[-1]] = -1
        j = int(dist.argmax())
        chosen.append(j)
        dist = np.where(dist < 0, -1, np.minimum(dist, np.linalg.norm(x[cand] - x[cand[j]], axis=1)))
    return cand[chosen]


def fill_budget(order, minutes, budget: float) -> tuple[list[int], float]:
    taken, used = [], 0.0
    for i in order:
        if used + minutes[i] > budget:
            break
        taken.append(int(i))
        used += float(minutes[i])
    return taken, used


def adjudicate(votes) -> tuple[int | None, str]:
    cast = [v for v in votes if v is not None]
    ones = sum(cast)
    zeros = len(cast) - ones
    if len(cast) < 2 or ones == zeros:
        return None, "escalate"
    return int(ones > zeros), "agreed" if 0 in (ones, zeros) else "majority"


def rater_disagreement(all_votes) -> list[float | None]:
    out = []
    for r in range(len(all_votes[0])):
        bad = n = 0
        for v in all_votes:
            label, _ = adjudicate(v[:r] + v[r + 1:])
            if v[r] is not None and label is not None:
                n += 1
                bad += v[r] != label
        out.append(bad / n if n else None)
    return out


def round_economics(items: int, minutes_per_item: float, rate: float, gain: float) -> dict:
    hours = items * minutes_per_item / 60
    cost = hours * rate
    return {"hours": hours, "cost": cost, "gain_per_100": 100 * gain / items,
            "cost_per_point": cost / gain if gain > 0 else None}


def utility_at_cost(curve, cost: float) -> float:
    reached = [(c, u) for c, u in curve if c <= cost]
    if not reached:
        raise ValueError("no point of the curve is affordable at this cost")
    return max(reached, key=lambda p: p[0])[1]
