"""Provided plumbing: synthetic eval logs with known effects. Not part of the exercise.

A row is {"user_id", "item_id", "slice", "repeat", "arm": "old"|"new", "passed": 0|1}.
Rows arrive in run order: the whole frozen set for repeat 0, then repeat 1, and so on.
"""
from __future__ import annotations

import numpy as np

# slice -> (share of users, old pass probability, true new-minus-old effect)
DEFAULT_SLICES = {
    "faq": (0.55, 0.90, 0.020),
    "code": (0.30, 0.80, 0.020),
    "structured_refund": (0.15, 0.90, -0.080),
}


def expand_counts(a: int, b: int, c: int, d: int, slice_name: str = "all") -> list[dict]:
    """Rows for a 2x2 table: one user, one item and one repeat per counted pair."""
    pairs = [(1, 1)] * a + [(1, 0)] * b + [(0, 1)] * c + [(0, 0)] * d
    rows = []
    for i, (old, new) in enumerate(pairs):
        for arm, passed in (("old", old), ("new", new)):
            rows.append({"user_id": f"{slice_name}-u{i}", "item_id": f"{slice_name}-i{i}",
                         "slice": slice_name, "repeat": 0, "arm": arm, "passed": passed})
    return rows


def generate(seed: int, n_users: int = 300, items_per_user: int = 4, repeats: int = 1,
             slices: dict | None = None, user_sd: float = 0.10,
             variant_shift: float = 0.0) -> list[dict]:
    """Synthetic paired log.

    user_sd: spread of a per-user effect on the NEW model (users differ in how the
             migration treats them), so rows from one user are correlated.
    variant_shift: added to every new-arm probability (stands for a prompt format
             variant that suits the new model more or less).
    """
    slices = slices or DEFAULT_SLICES
    rng = np.random.default_rng(seed)
    names = list(slices)
    shares = np.array([slices[n][0] for n in names])
    user_slice = rng.choice(len(names), size=n_users, p=shares / shares.sum())
    user_effect = rng.normal(0.0, user_sd, n_users)
    difficulty = rng.random((n_users, items_per_user))
    rows = []
    for r in range(repeats):
        noise = rng.random((n_users, items_per_user))
        for u in range(n_users):
            name = names[user_slice[u]]
            _, p_old, delta = slices[name]
            p_new = float(np.clip(p_old + delta + user_effect[u] + variant_shift, 0.0, 1.0))
            for i in range(items_per_user):
                # Items are frozen: the shared difficulty draw pairs the two arms.
                z = difficulty[u, i] if noise[u, i] > 0.15 else (noise[u, i] / 0.15)
                for arm, p in (("old", p_old), ("new", p_new)):
                    rows.append({"user_id": f"u{u}", "item_id": f"u{u}-i{i}", "slice": name,
                                 "repeat": r, "arm": arm, "passed": int(z < p)})
    return rows
