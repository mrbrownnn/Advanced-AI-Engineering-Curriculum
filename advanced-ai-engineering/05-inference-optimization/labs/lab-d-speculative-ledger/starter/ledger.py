"""The cycle ledger and the enable/disable policy (Lessons 5.5-5.7). You write the TODOs.

Times are milliseconds. Every rate names its denominator.
"""
from __future__ import annotations

from dataclasses import dataclass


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
    """Aggregate time per committed token over these cycles."""
    raise NotImplementedError("HINT: total time over total tokens.")


def mean_cycle_ratio(cycles) -> float:
    """Unweighted mean over cycles of T / A. Useful only to see why it misleads."""
    raise NotImplementedError("HINT: one ratio per cycle.")


def acceptance_per_proposed(cycles) -> float:
    """Accepted draft tokens divided by proposed draft tokens."""
    raise NotImplementedError("HINT: the token that the target adds was never proposed.")


def expected_committed(alpha: float, gamma: int) -> float:
    """E[A] under the i.i.d. model, for 0 <= alpha <= 1."""
    raise NotImplementedError("HINT: the closed form divides by 1 - alpha. What is the limit at alpha = 1?")


def iid_speedup(alpha: float, gamma: int, c: float) -> float:
    """Predicted wall-time factor; c = draft step time / target step time."""
    raise NotImplementedError("HINT: tokens per cycle over target steps per cycle.")


def max_concurrency(memory_gb: float, weights_gb: float, state_gb_per_request: float) -> int:
    """Requests that fit once all weights are loaded; 0 if the weights do not fit."""
    raise NotImplementedError("HINT: a draft model adds to both of the last two arguments.")


def speedup_interval(cycles, baseline_ms_per_token: float, seed: int = 0) -> tuple[float, float, float]:
    """(point, low, high) of baseline_ms_per_token / ms_per_token(cycles).

    95% percentile bootstrap, 1000 resamples. Cycles of one prompt share its
    difficulty, so resample PROMPTS with replacement and keep all their cycles.
    """
    raise NotImplementedError("HINT: per prompt you only need its total time and total tokens.")


def choose_gamma(cycles_by_gamma: dict, baseline_ms_per_token: float, min_speedup: float = 1.05) -> int:
    """Policy for one workload stratum: the proposal length to use, or 0 to disable.

    A gamma qualifies when the LOW end of its interval is at least min_speedup.
    Among those that qualify take the highest point estimate.
    """
    raise NotImplementedError("HINT: disabled is the default; speculation has to earn its place.")
