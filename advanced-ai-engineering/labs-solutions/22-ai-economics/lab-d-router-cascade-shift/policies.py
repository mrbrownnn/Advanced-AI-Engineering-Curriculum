"""Always-strong, threshold router and verify-then-escalate cascade."""
from __future__ import annotations

import math
from dataclasses import dataclass

from tasks import Costs, Task


@dataclass(frozen=True)
class Outcome:
    success: bool
    cost: float
    latency_s: float
    used_strong: bool
    wrong_accepted: bool = False


def route_strong(score, threshold: float) -> bool:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if score is None or math.isnan(score) or not 0.0 <= score <= 1.0:
        return True
    return score >= threshold


def calibrate_threshold(scores: list[float], strong_share: float) -> float:
    if not 0.0 <= strong_share <= 1.0 or not scores:
        raise ValueError("need scores and a share in [0, 1]")
    k = round(strong_share * len(scores))
    return 1.0 if k == 0 else sorted(scores, reverse=True)[k - 1]


def always_strong(task: Task, costs: Costs) -> Outcome:
    return Outcome(task.strong_correct, costs.strong, task.strong_s, True)


def router(task: Task, costs: Costs, threshold: float) -> Outcome:
    if route_strong(task.score, threshold):
        return Outcome(task.strong_correct, costs.router + costs.strong, task.strong_s, True)
    return Outcome(task.weak_correct, costs.router + costs.weak, task.weak_s, False)


def cascade(task: Task, costs: Costs) -> Outcome:
    accept = task.verifier_u < (task.t if task.weak_correct else task.f)
    cost = costs.weak + costs.verifier
    latency = task.weak_s + task.verifier_s
    if accept:
        return Outcome(task.weak_correct, cost, latency, False, not task.weak_correct)
    return Outcome(task.strong_correct, cost + costs.strong, latency + task.strong_s, True)
