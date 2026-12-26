"""Replica provisioning, fully loaded cost, and self-host versus API winners."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction


@dataclass(frozen=True)
class Plan:
    mu: float = 2.0                          # tasks/s per replica at the SLO
    headroom: float = 0.7                    # plan peak at most headroom * mu
    par: float = 3.0                         # peak-to-average arrival ratio
    r_min: int = 2                           # redundancy floor
    fixed_usd: Decimal = Decimal(9000)       # per month
    replica_usd: Decimal = Decimal(1825)     # per replica-month
    success: float = 0.999                   # self-hosted success rate
    api_task_usd: Decimal = Decimal("0.002362")  # API spend per task
    api_success: float = 0.999
    month_s: int = 2_592_000


def _exact(x) -> Fraction:
    return Fraction(str(x))


def mean_rate(tasks: int, plan: Plan) -> float:
    return tasks / plan.month_s


def replicas(tasks: int, plan: Plan) -> int:
    peak = Fraction(tasks, plan.month_s) * _exact(plan.par)
    usable = _exact(plan.mu) * _exact(plan.headroom)
    return max(plan.r_min, math.ceil(peak / usable))


def monthly_cost(tasks: int, plan: Plan) -> Decimal:
    return plan.fixed_usd + replicas(tasks, plan) * plan.replica_usd


def utilization(tasks: int, plan: Plan) -> float:
    return mean_rate(tasks, plan) / (replicas(tasks, plan) * plan.mu)


def capacity_margin(tasks: int, plan: Plan) -> float:
    return replicas(tasks, plan) * plan.mu * plan.headroom - mean_rate(tasks, plan) * plan.par


def cps_self(tasks: int, plan: Plan) -> Decimal:
    return monthly_cost(tasks, plan) / (tasks * Decimal(str(plan.success)))


def cps_api(plan: Plan) -> Decimal:
    return plan.api_task_usd / Decimal(str(plan.api_success))


def self_wins(tasks: int, plan: Plan) -> bool:
    return cps_self(tasks, plan) < cps_api(plan)


def win_intervals(lo: int, hi: int, plan: Plan) -> list[tuple[int, int]]:
    """Exact: within one replica count the winner flips at most once."""
    step = _exact(plan.mu) * _exact(plan.headroom) * plan.month_s / _exact(plan.par)
    per_task = _exact(plan.api_task_usd) * _exact(plan.success) / _exact(plan.api_success)
    out: list[tuple[int, int]] = []
    start = lo
    while start <= hi:
        r = replicas(start, plan)
        end = min(hi, math.floor(r * step))
        cost = _exact(plan.fixed_usd) + r * _exact(plan.replica_usd)
        first = max(start, math.floor(cost / per_task) + 1)
        if first <= end:
            if out and out[-1][1] + 1 == first:
                out[-1] = (out[-1][0], end)
            else:
                out.append((first, end))
        start = end + 1
    return out


def first_win(plan: Plan, hi: int = 100_000_000) -> int | None:
    found = win_intervals(1, hi, plan)
    return found[0][0] if found else None


def flip_points(winner, lo: float, hi: float, grid: int = 400, tol: float = 1e-6) -> list[float]:
    """Values of one input where the boolean winner(x) changes."""
    xs = [lo + (hi - lo) * i / grid for i in range(grid + 1)]
    out = []
    for a, b in zip(xs, xs[1:]):
        wa = winner(a)
        if winner(b) == wa:
            continue
        while b - a > tol * max(1.0, abs(b)):
            m = (a + b) / 2
            if winner(m) == wa:
                a = m
            else:
                b = m
        out.append((a + b) / 2)
    return out
