"""Provided. Failure logs, and a SIMULATED training job with asynchronous checkpoints.

Assumptions: a failure costs the restart time and all work after the restore point; a failure
during a restart starts the restart again; each snapshot in flight slows training by `drag`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from uploads import UploadQueue


def independent_failures(rng, mtbf: float, horizon: float) -> list[float]:
    return _until(horizon, lambda: rng.exponential(mtbf))


def bursty_failures(rng, mtbf: float, horizon: float, size: float = 4.0, spread: float = 1800.0) -> list[float]:
    """The same mean rate, but failures come in groups of `size` on average, about `spread` s apart."""
    out: list[float] = []
    for start in _until(horizon, lambda: rng.exponential(mtbf * size)):
        out += [start, *(start + np.cumsum(rng.exponential(spread, rng.geometric(1 / size) - 1)))]
    return sorted(float(t) for t in out if t < horizon)


def _until(horizon, gap):
    out, t = [], gap()
    while t < horizon:
        out.append(float(t))
        t += gap()
    return out


@dataclass(frozen=True)
class Policy:
    interval: float                     # useful seconds between snapshots
    max_in_flight: float = math.inf     # a snapshot that finds the queue full is skipped until there is room


@dataclass(frozen=True)
class Job:
    stall: float = 15.0         # exposed staging time per snapshot
    upload: float = 300.0       # seconds to write one snapshot to durable storage
    restart: float = 600.0
    drag: float = 0.005         # share of speed lost per snapshot in flight
    upload_failure: float = 0.0


def simulate(policy: Policy, job: Job, failures: list[float], horizon: float, seed: int = 0) -> dict:
    """useful: share of the horizon that became kept work. Also lost work, queue depth, and the crashes at
    which a staged snapshot was newer than the restore point (`false_claims`)."""
    rng = np.random.default_rng(seed)
    bad = rng.random(100_000) < job.upload_failure
    queue = UploadQueue(job.upload, policy.max_in_flight, lambda i: bool(bad[i]))
    todo = [t for t in failures if t < horizon] + [math.inf]
    now = progress = mark = staged = lost = overstated = 0.0
    deepest = crashes = false_claims = 0
    ages = []
    while now < horizon:
        depth = queue.depth(now)
        rate = max(0.05, 1 - job.drag * depth)
        due = now + max(0.0, mark + policy.interval - progress) / rate
        if due <= now + 1e-9:
            if queue.submit(progress, now):
                staged = mark = progress
                deepest = max(deepest, queue.depth(now))
                stop = min(now + job.stall, horizon)
                if todo[0] > stop:
                    now = stop
                    continue
                now = todo[0]       # the failure hits during the stall
            else:
                due = queue.next_finish(now)
        end = min(due, queue.next_finish(now), todo[0], horizon)
        progress += (end - now) * rate
        now = end
        if now >= todo[0]:
            crashes += 1
            point = queue.restore_point(now)
            ages.append(progress - point)
            lost += progress - point
            false_claims += staged > point
            overstated += staged - point
            queue.crash(now)
            progress = mark = staged = point
            while now >= todo[0]:
                now = todo.pop(0) + job.restart
    return {"useful": progress / horizon, "lost_hours": lost / 3600, "crashes": crashes, "false_claims": false_claims,
            "overstated_hours": overstated / 3600, "deepest_queue": deepest,
            "mean_age_at_crash": float(np.mean(ages)) if ages else 0.0}
