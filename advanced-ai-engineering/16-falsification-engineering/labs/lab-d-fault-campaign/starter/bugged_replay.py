"""Replay of a timing-dependent counterexample (Lesson 16.5, input 2).

Attempt 1's acknowledgement latency is log-normal. When it exceeds the client
timeout, the acknowledgement counts as lost and the client retries. Each replay
has its own reproducible seed so that any single run can be re-executed.
"""
from __future__ import annotations

import numpy as np

from payments import BUGGY, open_account, run, transfer

REPLAY_BITS = 5


def replay_seed(case_seed: int, index: int) -> int:
    """Seed of replay number `index` of the case."""
    return (case_seed << REPLAY_BITS) | (index & ((1 << REPLAY_BITS) - 1))


def replay_once(seed: int, median_ms: float = 80.0, sigma: float = 0.5,
                timeout_ms: float = 100.0) -> dict:
    latency = float(np.random.default_rng(seed).lognormal(np.log(median_ms), sigma))
    first = "ack_lost" if latency > timeout_ms else "none"
    out = run((open_account("B"), transfer("i1", "B", 1, (first, "none"))), BUGGY)
    return {"seed": seed, "latency_ms": latency, "reproduced": len(out.ledger) == 2}


def race_replay(n: int, case_seed: int, **timing) -> list[dict]:
    """n replays; one row per replay, failures and non-failures alike."""
    return [replay_once(replay_seed(case_seed, i), **timing) for i in range(n)]
