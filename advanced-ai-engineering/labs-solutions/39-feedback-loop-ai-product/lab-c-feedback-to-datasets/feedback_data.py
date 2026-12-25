"""Feedback to evaluation sets and KTO training data (Lessons 39.3, 39.4)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SELECTORS = ("random", "thumbs_down", "regenerate")
Z95 = 1.959963984540054


@dataclass(frozen=True)
class EvalItem:
    trace_id: str
    source_id: str
    selector: str
    label: bool          # adjudicated: True = defect
    guide_version: str
    rater_id: str
    added_day: int


def wilson(d: int, m: int) -> tuple[float, float]:
    """95% Wilson score interval for d successes in m trials. ValueError unless 0 <= d <= m, m > 0."""
    if m <= 0 or not 0 <= d <= m:
        raise ValueError("need 0 <= d <= m and m > 0")
    p, z2 = d / m, Z95 ** 2
    mid = (p + z2 / (2 * m)) / (1 + z2 / m)
    half = Z95 * np.sqrt(p * (1 - p) / m + z2 / (4 * m * m)) / (1 + z2 / m)
    return float(mid - half), float(mid + half)


def build_eval_set(exposures, budget: int, adjudicate, guide_version: str,
                   added_day: int, rng: np.random.Generator) -> list[EvalItem]:
    """Up to `budget` items per selector in SELECTORS, drawn without replacement.

    "random" draws from all exposures; "thumbs_down" and "regenerate" from exposures
    with that signal. The label is `adjudicate(exposure, rng)` -> (defect, rater_id);
    a signal is never a label. The same trace may appear under two selectors, and
    then it must carry ONE label (adjudicate it once).
    """
    pools = {"random": exposures,
             "thumbs_down": [e for e in exposures if e.thumbs_down],
             "regenerate": [e for e in exposures if e.regenerated]}
    labels, items = {}, []
    for name in SELECTORS:
        pool = pools[name]
        for i in rng.choice(len(pool), min(budget, len(pool)), replace=False):
            e = pool[i]
            if e.trace_id not in labels:
                labels[e.trace_id] = adjudicate(e, rng)
            label, rater = labels[e.trace_id]
            items.append(EvalItem(e.trace_id, e.source_id, name, label, guide_version, rater, added_day))
    return items


def selector_precision(items) -> dict[str, tuple[float, float, float]]:
    """selector -> (confirmed / reviewed, Wilson lo, Wilson hi)."""
    out = {}
    for name in {i.selector for i in items}:
        mine = [i.label for i in items if i.selector == name]
        out[name] = (sum(mine) / len(mine), *wilson(sum(mine), len(mine)))
    return out


def prevalence(items, exposures) -> float:
    """Defect rate over ALL exposures, estimated from a selector-built eval set.

    Which items were reviewed depended only on their signals (thumbs_down,
    regenerated) and chance. Count each trace once. Raises ValueError if some
    signal pattern that occurs in the exposures has no reviewed item.
    """
    by_trace = {e.trace_id: (e.thumbs_down, e.regenerated) for e in exposures}
    size: dict = {}
    for key in by_trace.values():
        size[key] = size.get(key, 0) + 1
    seen: dict = {}
    for trace, label in {i.trace_id: i.label for i in items}.items():
        seen.setdefault(by_trace[trace], []).append(label)
    if set(size) - set(seen):
        raise ValueError("a signal pattern has no reviewed item")
    return float(sum(n / len(by_trace) * np.mean(seen[k]) for k, n in size.items()))


def filter_votes(votes, max_per_user: int, min_age_days: float, max_per_day: int):
    """(kept_votes, manifest). Apply in this order; count each dropped vote once.

    1. "young_account": account_age_days < min_age_days.
    2. "rate": a user with more than max_per_day remaining votes on one day loses
       all of that user's votes for that day.
    3. "user_cap": keep each user's earliest max_per_user remaining votes
       (by day, then input order).
    manifest has exactly the keys "young_account", "rate", "user_cap".
    """
    aged = [v for v in votes if v.account_age_days >= min_age_days]
    per_day: dict = {}
    for v in aged:
        per_day[v.user_id, v.day] = per_day.get((v.user_id, v.day), 0) + 1
    calm = [v for v in aged if per_day[v.user_id, v.day] <= max_per_day]
    used: dict = {}
    kept = []
    for v in sorted(calm, key=lambda v: v.day):
        used[v.user_id] = used.get(v.user_id, 0) + 1
        if used[v.user_id] <= max_per_user:
            kept.append(v)
    return kept, {"young_account": len(votes) - len(aged), "rate": len(aged) - len(calm),
                  "user_cap": len(calm) - len(kept)}


def lambda_d_range(n_d: int, n_u: int, lambda_u: float = 1.0) -> tuple[float, float]:
    """(lo, hi) for lambda_D so that lambda_D n_D / (lambda_U n_U) is in [1, 1.5]."""
    if n_d <= 0 or n_u <= 0:
        raise ValueError("both classes must be present")
    base = lambda_u * n_u / n_d
    return base, 1.5 * base


def kto_loss(r: float, desirable: bool, lam: float, beta: float, z0: float) -> float:
    """Per-example KTO loss lambda_y - v (Lesson 39.4). `r` = log pi/pi_ref."""
    margin = beta * (r - z0 if desirable else z0 - r)
    return float(lam * (1 - 1 / (1 + np.exp(-margin))))


def edit_cost(a: list[str], b: list[str]) -> float:
    """Token Levenshtein distance divided by max(len(a), len(b)). 0.0 if both are empty."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    longest = max(len(a), len(b))
    return prev[-1] / longest if longest else 0.0
