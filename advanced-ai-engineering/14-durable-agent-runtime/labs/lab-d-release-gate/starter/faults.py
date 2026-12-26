"""Fault-injection strategies, oracle and capacity arithmetic. Lessons 14.5, 14.4."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Trial:
    """Keyword arguments for pipeline.run_trial."""
    index: int | None = None    # crash at this boundary number
    at: float | None = None     # or at this simulated time
    downtime: float = 1.0       # seconds until restart


def targeted_plan(labels: list[str], budget: int) -> list[Trial]:
    """`budget` trials that walk the boundaries of a no-crash trace in order, starting
    again from the first if budget exceeds len(labels). Short downtime."""
    raise NotImplementedError("HINT: every boundary gets an opportunity")


def generic_plan(duration_s: float, budget: int, rng: random.Random,
                 downtime: Callable[[random.Random], float]) -> list[Trial]:
    """`budget` restarts at uniformly random times in [0, duration_s), with random
    downtime. No knowledge of boundaries."""
    raise NotImplementedError("HINT: a restart test does not know where the code is")


def judge(expected: dict[str, int], observed: dict[str, int], finished: bool) -> list[str]:
    """Sorted violations: "duplicate:<effect>", "lost:<effect>", "stuck"."""
    raise NotImplementedError("HINT: compare effects, not the workflow's final status")


def rates(results: list[tuple[str, bool]]) -> dict:
    """results: (injection point, failed). Return
    {"opportunities", "failures", "rate", "by_point": {point: (failures, opportunities)}}."""
    raise NotImplementedError("HINT: a count without a denominator compares nothing")


def schedule_recovery(replay_s: list[float], slots: int) -> list[float]:
    """Replays queued at time 0, served in list order by `slots` parallel workers.
    Return each replay's finish time (same order)."""
    raise NotImplementedError("HINT: each next run takes the slot that frees first")
