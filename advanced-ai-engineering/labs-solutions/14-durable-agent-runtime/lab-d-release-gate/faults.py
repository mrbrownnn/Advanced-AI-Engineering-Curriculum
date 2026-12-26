"""Reference injection strategies, oracle and capacity arithmetic."""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Trial:
    index: int | None = None
    at: float | None = None
    downtime: float = 1.0


def targeted_plan(labels: list[str], budget: int) -> list[Trial]:
    return [Trial(index=i % len(labels)) for i in range(budget)]


def generic_plan(duration_s: float, budget: int, rng: random.Random,
                 downtime: Callable[[random.Random], float]) -> list[Trial]:
    return [Trial(at=rng.random() * duration_s, downtime=downtime(rng)) for _ in range(budget)]


def judge(expected: dict[str, int], observed: dict[str, int], finished: bool) -> list[str]:
    out = [] if finished else ["stuck"]
    for effect, want in expected.items():
        got = observed.get(effect, 0)
        if got != want:
            out.append(f"{'duplicate' if got > want else 'lost'}:{effect}")
    return sorted(out)


def rates(results: list[tuple[str, bool]]) -> dict:
    by_point: dict[str, tuple[int, int]] = {}
    for point, failed in results:
        f, n = by_point.get(point, (0, 0))
        by_point[point] = (f + failed, n + 1)
    failures = sum(f for f, _ in by_point.values())
    return {"opportunities": len(results), "failures": failures,
            "rate": failures / len(results) if results else 0.0, "by_point": by_point}


def schedule_recovery(replay_s: list[float], slots: int) -> list[float]:
    free = [0.0] * slots
    done = []
    for cost in replay_s:
        finish = heapq.heappop(free) + cost
        heapq.heappush(free, finish)
        done.append(finish)
    return done
