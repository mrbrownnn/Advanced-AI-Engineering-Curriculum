"""Measurements. Every ratio is over OFFERED tasks, so failed tasks still cost money."""
from __future__ import annotations

Z = 1.96


def cost_per_success(tokens: list[int], successes: list[bool], usd_per_token: float) -> float:
    """USD spent on all offered tasks divided by successes. No success: math.inf."""
    raise NotImplementedError("HINT: who pays for the tasks that failed?")


def independent_diff(k_a: int, n_a: int, k_b: int, n_b: int) -> tuple[float, float, float]:
    """(a - b, low, high): 95% normal interval for two independent success proportions."""
    raise NotImplementedError("HINT: Lesson 37.1 worked example, step 1")


def paired_diff(a: list[bool], b: list[bool]) -> tuple[float, float, float]:
    """(mean a - b, low, high) when both arms ran the SAME tasks in the same order.

    Normal 95% interval from the per-task differences (sample standard deviation).
    Raise ValueError for different lengths or fewer than two tasks.
    """
    raise NotImplementedError("HINT: subtract task by task first, then look at the spread")


def critical_path(plan_s: float, worker_s: list[float], synth_s: float, parallel: bool) -> float:
    """Wall seconds of plan, workers, synthesis (Lesson 37.2)."""
    raise NotImplementedError("HINT: which workers does the lead actually wait for?")


def debate_input_tokens(n: int, rounds: int, q: int, a: int) -> int:
    """Total input tokens of full-concatenation debate (Lesson 37.5)."""
    raise NotImplementedError("HINT: count calls per round, then what each call reads")


def summarize(outcomes: list, usd_per_token: float = 5e-6) -> dict:
    """Aggregate a list of Outcome. Keys:

    offered, success, tokens_per_task (measured), requested_tokens_per_task (input + output
    + REQUESTED thinking), calls_per_task, success_per_1k_tokens (measured),
    cost_per_success (measured), wall_s (mean). Raise ValueError on an empty list.
    """
    raise NotImplementedError("HINT: keep requested and measured spend side by side")
