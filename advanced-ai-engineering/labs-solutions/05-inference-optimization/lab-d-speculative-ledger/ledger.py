"""Reference: the cycle ledger and the enable/disable policy (Lessons 5.5-5.7).

Times are milliseconds. Every rate names its denominator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cycle:
    prompt: int          # which request
    proposed: int        # draft tokens proposed
    accepted: int        # draft tokens accepted by the target
    committed: int       # tokens the client received from this cycle
    draft_ms: float
    verify_ms: float
    bookkeeping_ms: float

    @property
    def total_ms(self) -> float:
        return self.draft_ms + self.verify_ms + self.bookkeeping_ms


def ms_per_token(cycles) -> float:
    return sum(c.total_ms for c in cycles) / sum(c.committed for c in cycles)


def mean_cycle_ratio(cycles) -> float:
    return sum(c.total_ms / c.committed for c in cycles) / len(cycles)


def acceptance_per_proposed(cycles) -> float:
    return sum(c.accepted for c in cycles) / sum(c.proposed for c in cycles)


def expected_committed(alpha: float, gamma: int) -> float:
    return gamma + 1.0 if alpha == 1 else (1 - alpha ** (gamma + 1)) / (1 - alpha)


def iid_speedup(alpha: float, gamma: int, c: float) -> float:
    return expected_committed(alpha, gamma) / (gamma * c + 1)


def max_concurrency(memory_gb: float, weights_gb: float, state_gb_per_request: float) -> int:
    return max(0, math.floor((memory_gb - weights_gb) / state_gb_per_request))


def speedup_interval(cycles, baseline_ms_per_token: float, seed: int = 0) -> tuple[float, float, float]:
    totals = {}
    for c in cycles:
        t, a = totals.get(c.prompt, (0.0, 0))
        totals[c.prompt] = (t + c.total_ms, a + c.committed)
    data = np.array(list(totals.values()))
    pick = np.random.default_rng(seed).integers(0, len(data), (1000, len(data)))
    sums = data[pick].sum(axis=1)
    low, high = np.quantile(baseline_ms_per_token * sums[:, 1] / sums[:, 0], [0.025, 0.975])
    return baseline_ms_per_token / ms_per_token(cycles), float(low), float(high)


def choose_gamma(cycles_by_gamma: dict, baseline_ms_per_token: float, min_speedup: float = 1.05) -> int:
    best, best_point = 0, 0.0
    for gamma, cycles in cycles_by_gamma.items():
        point, low, _ = speedup_interval(cycles, baseline_ms_per_token)
        if low >= min_speedup and point > best_point:
            best, best_point = gamma, point
    return best
