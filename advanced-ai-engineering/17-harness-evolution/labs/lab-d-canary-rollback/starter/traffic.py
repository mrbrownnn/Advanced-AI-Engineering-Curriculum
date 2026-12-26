"""Provided plumbing: synthetic canary traffic. Not part of the exercise."""
from __future__ import annotations

import numpy as np


def session_counts(rng, reps: int, sessions: int, m: int, p: float, icc: float) -> np.ndarray:
    """Successes per session, shape (reps, sessions), m requests each (beta-binomial).
    icc is the correlation between two requests of one session.
    """
    if icc <= 0:
        return rng.binomial(m, p, (reps, sessions))
    scale = 1 / icc - 1
    return rng.binomial(m, rng.beta(p * scale, (1 - p) * scale, (reps, sessions)))


def shift_log(seed: int, n: int = 20000, true_effect: float = 0.0,
              hard_share_before: float = 0.2, hard_share_during: float = 0.4) -> list[dict]:
    """Rows {"period": "before"|"during", "arm": "control"|"canary", "segment", "passed"}.

    Before the rollout everything is control. During it, 50% is canary, assigned at
    random. The traffic mix gets harder during the rollout.
    """
    rng = np.random.default_rng(seed)
    base = {"easy": 0.97, "hard": 0.85}
    rows = []
    for period, share in (("before", hard_share_before), ("during", hard_share_during)):
        for _ in range(n):
            segment = "hard" if rng.random() < share else "easy"
            arm = "canary" if period == "during" and rng.random() < 0.5 else "control"
            p = base[segment] + (true_effect if arm == "canary" else 0.0)
            rows.append({"period": period, "arm": arm, "segment": segment,
                         "passed": int(rng.random() < p)})
    return rows
