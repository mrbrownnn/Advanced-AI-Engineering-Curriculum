"""Provided. Settings, synthetic lengths, records, and window metrics. All times are simulated seconds."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HARD_LIMIT = 32768      # tokens; no response is longer


@dataclass(frozen=True)
class Config:
    batch: int = 128                # B, trajectories per update
    gpus: int = 16                  # all GPUs
    rollout_gpus: int = 8           # used for generation when disaggregated; the rest train
    slots_per_gpu: int = 8          # sequences decoded at once on one GPU
    rate: float = 30.0              # tokens/s of one sequence, constant
    train_gpu_seconds: float = 960  # log-prob pass plus update for one batch, split over training GPUs
    model_bytes: float = 14e9       # 7e9 parameters x 2 bytes
    local_bandwidth: float = 50e9   # bytes/s, colocated reshard
    link_bandwidth: float = 3.125e9  # bytes/s between pools (25 Gb/s)
    sync_every: int = 1             # push weights after every k-th update


@dataclass
class Trajectory:
    index: int                      # 0-based start order; N_r in the README is index + 1
    length: int
    start: float
    end: float
    version_start: int              # weights on the rollout side when it started
    version_end: int                # weights on the rollout side when it finished
    consumed_by: int | None = None  # version of the policy that trains on it


@dataclass
class Update:
    version: int                    # version before the update
    start: float
    end: float                      # end of the update, before any weight push
    pushed: float                   # end of the push; equals `end` when nothing is pushed


@dataclass
class Run:
    name: str
    slots: int
    batch: int
    updates: list[Update] = field(default_factory=list)
    trajectories: list[Trajectory] = field(default_factory=list)    # finished ones, in order of finishing


def draw_lengths(n: int, sigma: float, seed: int, mean: float = 3000) -> np.ndarray:
    """Synthetic log-normal lengths. A larger sigma is a heavier tail around the same target
    mean (before clipping to HARD_LIMIT). sigma = 0 makes all lengths equal."""
    z = np.random.default_rng([41, seed]).normal(size=n)
    return np.clip(np.round(mean * np.exp(sigma * z - sigma ** 2 / 2)), 16, HARD_LIMIT).astype(int)


def window_metrics(run: Run, warmup: int = 5, cap: int | None = None) -> dict:
    """Rates between the end of update `warmup` - 1 and the end of the last update.

    A trajectory with length == cap counts as truncated: it was trained with zero weight.
    """
    t0, t1 = run.updates[warmup - 1].pushed, run.updates[-1].pushed
    span, kept = t1 - t0, run.updates[warmup:]

    def overlap(a, b):
        return max(min(b, t1) - max(a, t0), 0.0)
    used = [t for t in run.trajectories if t.consumed_by is not None and t.consumed_by >= warmup]
    good = [t for t in used if cap is None or t.length < cap]
    return {"seconds_per_update": span / len(kept),
            "trainer_busy": sum(overlap(u.start, u.end) for u in kept) / span,
            "rollout_busy": sum(overlap(t.start, t.end) for t in run.trajectories) / (run.slots * span),
            "samples_per_s": len(good) / span, "truncated": 1 - len(good) / len(used),
            "mean_length_used": float(np.mean([t.length for t in good]))}
