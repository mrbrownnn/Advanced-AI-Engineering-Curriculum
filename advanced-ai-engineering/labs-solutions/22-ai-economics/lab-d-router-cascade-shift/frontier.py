"""Policy summaries, the analytic cascade model and the hard-gated choice."""
from __future__ import annotations

import math

from accounting import wilson


def summarize(outcomes: list) -> dict:
    n = len(outcomes)
    if not n:
        raise ValueError("no outcomes")
    ok = sum(o.success for o in outcomes)
    cost = sum(o.cost for o in outcomes) / n
    ordered = sorted(o.latency_s for o in outcomes)
    return {
        "n": n,
        "success": ok / n,
        "interval": wilson(ok, n),
        "cost_per_task": cost,
        "cps": cost * n / ok if ok else None,
        "p95_s": ordered[math.ceil(95 * n / 100) - 1],
        "strong_share": sum(o.used_strong for o in outcomes) / n,
        "wrong_accepted": sum(o.wrong_accepted for o in outcomes),
    }


def paired_difference(a: list, b: list) -> tuple[float, float, float]:
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need the same tasks, at least two")
    d = [x.success - y.success for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    half = 1.96 * math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1) / n)
    return mean, mean - half, mean + half


def cascade_model(a: float, t: float, f: float, b: float, c_weak: float,
                  c_verifier: float, c_strong: float) -> dict:
    escalation = 1 - (a * t + (1 - a) * f)
    return {"escalation": escalation,
            "cost": c_weak + c_verifier + escalation * c_strong,
            "success": a * t + escalation * b,
            "wrong_accepted": (1 - a) * f}


def select(options: list[dict], success_floor: float, latency_ceiling_s: float) -> dict:
    rejected = {}
    survivors = []
    for o in options:
        reasons = []
        if o["success_lcb"] < success_floor:
            reasons.append("quality")
        if o["p95_s"] > latency_ceiling_s:
            reasons.append("latency")
        if not o.get("policy_ok", True):
            reasons.append("policy")
        if o.get("capacity", math.inf) < o.get("peak", 0):
            reasons.append("capacity")
        if reasons:
            rejected[o["name"]] = reasons
        else:
            survivors.append(o)
    ranked = sorted(survivors, key=lambda o: o["cps"])
    return {"winner": ranked[0]["name"] if ranked else None,
            "feasible": [o["name"] for o in ranked], "rejected": rejected}
