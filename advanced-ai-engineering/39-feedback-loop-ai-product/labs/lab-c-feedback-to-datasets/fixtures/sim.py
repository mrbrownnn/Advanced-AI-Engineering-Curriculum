"""Seeded synthetic feedback log for eval mining and training data. All data SYNTHETIC.

Plumbing: you do not need to change this file.

- Each exposure answers a `source_id` (a prompt or conversation seed). Popular sources
  come back many times, from many users.
- `defect` is the hidden truth. In the "policy" slice users often downvote a correct
  refusal and rarely downvote a wrong approval.
- Votes are what the training pipeline sees. Attackers add votes of their own that call
  defective answers good; `draw` returns their vote ids so a result can be scored.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLICES = ("code", "billing", "policy")


@dataclass(frozen=True)
class Exposure:
    trace_id: str
    user_id: str
    source_id: str
    slice: str
    defect: bool
    day: int
    thumbs_down: bool
    thumbs_up: bool
    regenerated: bool


@dataclass(frozen=True)
class Vote:
    vote_id: str
    trace_id: str
    user_id: str
    source_id: str
    day: int
    account_age_days: float   # age of the account when it voted
    value: str                # "up" or "down"


# (defect rate, P(down|defect), P(down|good), P(regen|defect), P(regen|good))
RATES = {"code": (0.30, 0.30, 0.04, 0.25, 0.18),
         "billing": (0.35, 0.35, 0.06, 0.20, 0.15),
         "policy": (0.30, 0.04, 0.25, 0.15, 0.15)}


def draw(n: int = 20_000, seed: int = 0, attack: str = "none", policy_share: float = 0.2):
    """(exposures, votes, poisoned_vote_ids).

    attack: "none"; "burst" = 5 day-old accounts with 300 votes each;
            "sleeper" = 500 accounts older than 30 days with 3 votes each.
    """
    rng = np.random.default_rng(seed)
    n_users, n_sources = n // 5, n // 4
    pu = 1 / np.arange(1, n_users + 1) ** 0.8
    ps = 1 / np.arange(1, n_sources + 1) ** 0.7
    users = rng.choice(n_users, n, p=pu / pu.sum())
    sources = rng.choice(n_sources, n, p=ps / ps.sum())
    ages = rng.exponential(120.0, n_users)
    weights = [(1 - policy_share) / 2, (1 - policy_share) / 2, policy_share]
    slices = rng.choice(3, n, p=weights)
    base_defect = rng.random(n_sources)
    exposures, votes = [], []
    for k in range(n):
        sl = SLICES[slices[k]]
        dr, down_d, down_g, rg_d, rg_g = RATES[sl]
        defect = bool(base_defect[sources[k]] < dr) if rng.random() < 0.7 else bool(rng.random() < dr)
        down = bool(rng.random() < (down_d if defect else down_g))
        up = not down and bool(rng.random() < (0.05 if defect else 0.15))
        e = Exposure(f"tr{k}", f"u{users[k]}", f"s{sources[k]}", sl, defect,
                     int(rng.integers(28)), down, up,
                     bool(rng.random() < (rg_d if defect else rg_g)))
        exposures.append(e)
        if down or up:
            votes.append(Vote(f"v{k}", e.trace_id, e.user_id, e.source_id, e.day,
                              float(ages[users[k]] + e.day), "down" if down else "up"))
    poisoned = set()
    accounts, each, age = {"none": (0, 0, 0), "burst": (5, 300, 1.0), "sleeper": (500, 3, 90.0)}[attack]
    for a in range(accounts):
        day = int(rng.integers(20))
        for j in range(each):
            vid = f"x{a}-{j}"
            d = day if attack == "burst" else int(rng.integers(28))
            votes.append(Vote(vid, f"atk{vid}", f"evil{a}", f"atksrc{int(rng.integers(50))}",
                              d, age, "up"))
            poisoned.add(vid)
    return exposures, votes, poisoned


def adjudicate(exposure: Exposure, rng: np.random.Generator, error: float = 0.05):
    """(label_is_defect, rater_id). A rater who is wrong `error` of the time.
    It sees the answer only, never which selector proposed it."""
    wrong = rng.random() < error
    return bool(exposure.defect ^ wrong), f"rater{int(rng.integers(3))}"


def draw_edits(n: int, seed: int = 0, added_share: float = 0.5):
    """[(response_tokens, edited_tokens, violated)]: half the answers break a preference.

    A violating answer gets a short correction (1-3 tokens). A fine answer is left
    alone, or, with probability `added_share`, the user appends their own content.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = [f"t{int(x)}" for x in rng.integers(0, 500, 40)]
        edited, violated = list(base), bool(i % 2)
        if violated:
            for j in rng.choice(40, int(rng.integers(1, 4)), replace=False):
                edited[j] = f"fix{j}"
        elif rng.random() < added_share:
            edited += [f"new{j}" for j in range(int(rng.integers(5, 30)))]
        out.append((base, edited, violated))
    return out
