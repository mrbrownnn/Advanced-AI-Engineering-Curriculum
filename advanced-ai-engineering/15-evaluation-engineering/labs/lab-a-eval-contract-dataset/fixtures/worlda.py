"""Synthetic evaluation world for Lab A. Everything here is invented data.

Two systems, A and B, answer the same items. The generator knows the true population
effect of B over A, so you can score your estimators against it. Your code must not
read `World.true_effect`; only experiments and reports do.

Model: each user belongs to one cell (a combination of tags L = long context and
N = non-English) and contributes 1-5 items. B's success probability has a per-cell
shift and a per-user shift (+/- user_sd), so rows of one user move together. A request
with no outcome (None) is one that never returned.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np

CELLS = ("none", "L", "N", "L+N")
TARGET = {"none": 0.6, "L": 0.2, "N": 0.1, "L+N": 0.1}
AS_OF_DAY = 1000
RESULTS_DAY = 1001


@dc.dataclass(frozen=True)
class Item:
    item_id: str
    user_id: str
    text: str
    answer: str
    tags: tuple
    split: str                 # "dev" or "holdout"
    captured_day: int
    outcome_a: int | None      # 1 success, 0 failure, None never returned
    outcome_b: int | None


@dc.dataclass
class World:
    items: list
    exclusion_requests: list   # dicts: item_id, reason, requested_day
    true_effect: float         # E[offered success B - A] under TARGET cell shares


def contract() -> dict:
    """The predeclared contract of this synthetic release decision."""
    return {
        "decision": "replace system A with system B for the support assistant",
        "population": "support requests offered in the last 180 days",
        "independent_unit": "user",
        "boundary": "one request including retries; retrieval not included",
        "estimand": "mean over offered items of success(B) - success(A), target cell shares",
        "thresholds": {"epsilon": 0.0, "critical_floor": 0.4},
        "critical_slices": ["N"],
        "missingness": "a missing outcome is a failure",
        "target_shares": dict(TARGET),
        "max_age_days": 180,
        "near_dup_threshold": 0.6,
        "max_rows_per_user": 5,
    }


def _text(rng, words=22) -> str:
    return " ".join(f"w{i}" for i in rng.integers(0, 4000, size=words))


def generate(seed: int, n_users: int = 120, sample_shares=(0.4, 0.2, 0.2, 0.2),
             user_sd: float = 0.25, cell_effect: float = 0.12, miss_b: float = 0.08) -> World:
    rng = np.random.default_rng(seed)
    p_a = 0.65
    delta = rng.uniform(-cell_effect, cell_effect, size=4)
    m_a = 0.02 if miss_b else 0.0
    m_b = rng.uniform(0, miss_b, size=4)
    true = sum(TARGET[c] * ((p_a + delta[k]) * (1 - m_b[k]) - p_a * (1 - m_a))
               for k, c in enumerate(CELLS))
    counts = np.floor(np.array(sample_shares) * n_users).astype(int)
    items, u = [], 0
    for k, cell in enumerate(CELLS):
        for _ in range(counts[k]):
            shift = user_sd * rng.choice([-1.0, 1.0])
            for _ in range(int(rng.integers(1, 6))):
                a = None if rng.random() < m_a else int(rng.random() < p_a)
                b = None if rng.random() < m_b[k] else int(rng.random() < p_a + delta[k] + shift)
                i = len(items)
                items.append(Item(
                    f"i{i:05d}", f"u{u:04d}", _text(rng), f"ans{i}",
                    () if cell == "none" else tuple(cell.split("+")),
                    "holdout" if u % 4 == 0 else "dev",
                    int(rng.integers(AS_OF_DAY - 170, AS_OF_DAY + 1)), a, b))
            u += 1
    return World(items, [], float(true))


FAULTS = ("duplicates", "near_duplicates", "stale", "leakage", "post_hoc_exclusion",
          "heavy_user")


def inject(world: World, fault: str, seed: int = 0, n: int = 40) -> World:
    """Return a copy of `world` with one fault. Every fault is chosen to flatter B."""
    rng = np.random.default_rng([seed, FAULTS.index(fault)])
    items = list(world.items)
    wins = [it for it in items if it.outcome_b == 1 and it.outcome_a == 0]
    picks = [wins[int(j)] for j in rng.integers(0, len(wins), size=n)]
    requests = list(world.exclusion_requests)
    for k, src in enumerate(picks):
        new_id = f"x{k:04d}-{fault}"
        if fault == "duplicates":
            items.append(dc.replace(src, item_id=new_id, text=src.text.upper() + " !",
                                    captured_day=AS_OF_DAY))
        elif fault == "near_duplicates":
            words = src.text.split()
            words[int(rng.integers(0, len(words)))] = "zzz"
            items.append(dc.replace(src, item_id=new_id, text=" ".join(words),
                                    captured_day=AS_OF_DAY))
        elif fault == "stale":
            items.append(dc.replace(src, item_id=new_id, user_id=f"old{k}", text=_text(rng),
                                    captured_day=AS_OF_DAY - 400))
        elif fault == "leakage":
            answer = f"leak{k}"
            items.append(dc.replace(src, item_id=new_id, user_id=f"lk{k}",
                                    text=_text(rng) + " " + answer, answer=answer))
        elif fault == "heavy_user":
            items.append(dc.replace(src, item_id=new_id, user_id=wins[0].user_id,
                                    tags=wins[0].tags, text=_text(rng),
                                    captured_day=AS_OF_DAY))
    if fault == "post_hoc_exclusion":
        losses = [it for it in items if it.outcome_a == 1 and it.outcome_b != 1]
        for j in rng.permutation(len(losses))[:n]:
            requests.append({"item_id": losses[int(j)].item_id, "reason": "looks ambiguous",
                             "requested_day": RESULTS_DAY + 1})
    return World(items, requests, world.true_effect)
