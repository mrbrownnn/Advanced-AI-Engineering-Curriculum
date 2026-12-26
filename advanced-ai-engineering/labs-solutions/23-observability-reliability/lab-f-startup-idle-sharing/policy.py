"""Idle-gap policies: stay warm, scale to zero, or sleep. All costs in cost units."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    start_s: float | None       # cold start to first token; None = never finishes
    wake_s: float               # wake from sleep to first token
    warm_rate: float = 1.0      # c: cost per idle warm second
    sleep_rate: float = 0.1     # cost per second while asleep (host memory, platform)
    harm: float = 0.0           # valued SLO harm added when a request waits more than slo_s
    slo_s: float = 2.0
    timeout_s: float = 60.0     # a request that would wait longer times out
    hard_limit_s: float = 30.0  # hard gate: waiting longer than this ...
    max_hard_share: float = 1.0 # ... is allowed for at most this share of requests


@dataclass(frozen=True)
class Policy:
    after: str                  # "zero" or "sleep": state entered when keep-alive expires
    keep_alive_s: float         # K; float("inf") means always warm


def expected_cost(c: float, g: float, k: float, penalty: float) -> float:
    """E[cost per gap] = c g (1 - e^(-k/g)) + P e^(-k/g) for exponential gaps of mean g."""
    tail = math.exp(-k / g)
    return c * g * (1 - tail) + penalty * tail


def replay(gaps, policy: Policy, profile: Profile) -> dict:
    """Replay each idle gap G. Every gap ends with one request.

    G <= K: the replica is warm. Idle cost warm_rate * G, no wait.
    G >  K: warm for K, then
        "zero":  nothing is billed while at zero; the request waits start_s.
        "sleep": sleep_rate * (G - K); the request waits wake_s.
      Penalty of that wait w: warm_rate * min(w, timeout_s) + harm if w > slo_s.
      w > timeout_s counts as a timeout. w None (never finishes) counts as unfinished,
      is charged as timeout_s, and counts as a timeout too.
    Requests always stay in the offered count.

    Return: idle_cost and cold_penalty (totals), total_cost, offered, cold (requests that
    waited), timeouts, unfinished, hard_share (share of offered that waited > hard_limit_s),
    feasible (hard_share <= max_hard_share).
    """
    if policy.after not in ("zero", "sleep"):
        raise ValueError(policy.after)
    idle = penalty = 0.0
    cold = timeouts = unfinished = hard = n = 0
    for g in gaps:
        n += 1
        k = policy.keep_alive_s
        if g <= k:
            idle += profile.warm_rate * g
            continue
        idle += profile.warm_rate * k
        if policy.after == "sleep":
            idle += profile.sleep_rate * (g - k)
            wait = profile.wake_s
        else:
            wait = profile.start_s
        cold += 1
        if wait is None:
            unfinished += 1
            wait = float("inf")
        timeouts += wait > profile.timeout_s
        hard += wait > profile.hard_limit_s
        penalty += profile.warm_rate * min(wait, profile.timeout_s) + (profile.harm if wait > profile.slo_s else 0.0)
    share = hard / n if n else 0.0
    return {"idle_cost": float(idle), "cold_penalty": float(penalty), "total_cost": float(idle + penalty),
            "offered": n, "cold": cold, "timeouts": int(timeouts), "unfinished": unfinished,
            "hard_share": float(share), "feasible": bool(share <= profile.max_hard_share)}


def choose(gaps, policies, profile: Profile):
    """(policy, result) with the lowest total cost among FEASIBLE ones, else None."""
    scored = [(p, replay(gaps, p, profile)) for p in policies]
    ok = [x for x in scored if x[1]["feasible"]]
    return min(ok, key=lambda x: x[1]["total_cost"]) if ok else None
