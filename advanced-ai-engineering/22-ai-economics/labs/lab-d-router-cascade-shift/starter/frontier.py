"""Policy summaries, the analytic cascade model and the hard-gated choice
(Lessons 22.5 and 22.6).
"""
from __future__ import annotations


def summarize(outcomes: list) -> dict:
    """Keys: n, success, interval (Wilson, from LAB C), cost_per_task,
    cps (total cost / successes, None if none), p95_s (nearest rank),
    strong_share, wrong_accepted (count). ValueError on an empty list.
    """
    raise NotImplementedError("HINT: all spend belongs in the numerator, failures included")


def paired_difference(a: list, b: list) -> tuple[float, float, float]:
    """(mean success of a minus b, lower, upper): normal 95% interval on the
    per-task differences, sample variance. ValueError unless same length >= 2.
    """
    raise NotImplementedError("HINT: the same task ran under both policies")


def cascade_model(a: float, t: float, f: float, b: float, c_weak: float,
                  c_verifier: float, c_strong: float) -> dict:
    """Analytic cascade (CLM-022). Keys: escalation, cost, success, wrong_accepted
    (share of all tasks). b is strong success ON ESCALATED tasks.
    """
    raise NotImplementedError("HINT: start from the share of weak answers that get accepted")


def select(options: list[dict], success_floor: float, latency_ceiling_s: float) -> dict:
    """Gate first, rank second.

    Each option: name, success_lcb, p95_s, cps, optional policy_ok (True) and
    optional capacity and peak (tasks/s). Bounds are inclusive: LCB == floor and
    P95 == ceiling pass, capacity == peak passes.
    Returns {"winner": name or None, "feasible": [names, cheapest first],
    "rejected": {name: [reasons]}} with reasons from "quality", "latency",
    "policy", "capacity", in that order.
    """
    raise NotImplementedError("HINT: would a free option that breaks a gate be legal?")
