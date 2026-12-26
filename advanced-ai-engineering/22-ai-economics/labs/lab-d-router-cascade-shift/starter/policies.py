"""Always-strong, threshold router and verify-then-escalate cascade (Lesson 22.5)."""
from __future__ import annotations

from dataclasses import dataclass

from tasks import Costs, Task


@dataclass(frozen=True)
class Outcome:
    success: bool
    cost: float                  # USD for everything this task executed
    latency_s: float             # everything the user waited for
    used_strong: bool
    wrong_accepted: bool = False  # cascade only: a wrong weak answer was delivered


def route_strong(score, threshold: float) -> bool:
    """Route strong when score >= threshold. A missing, NaN or out-of-range score
    fails to strong. ValueError if threshold is outside [0, 1].
    """
    raise NotImplementedError("HINT: decide what an unusable estimate should do before comparing")


def calibrate_threshold(scores: list[float], strong_share: float) -> float:
    """Threshold that sends round(strong_share * n) of these scores to strong
    (more only if scores tie). strong_share == 0 returns 1.0. ValueError for an
    empty list or a share outside [0, 1].
    """
    raise NotImplementedError("HINT: a share is a quantile of scores, not a success rate")


def always_strong(task: Task, costs: Costs) -> Outcome:
    raise NotImplementedError("HINT: one stage")


def router(task: Task, costs: Costs, threshold: float) -> Outcome:
    """The router runs before generation; then exactly one model runs.
    Routing latency is taken as zero."""
    raise NotImplementedError("HINT: which costs does every routed task pay?")


def cascade(task: Task, costs: Costs) -> Outcome:
    """Weak model, then verifier, then the strong model if the verifier rejects.
    The verifier accepts iff task.verifier_u < (task.t if weak is correct else task.f).
    """
    raise NotImplementedError("HINT: which stages execute on every task, and where can a wrong answer end?")
