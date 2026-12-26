"""Replica provisioning, fully loaded cost, and self-host versus API winners
(Lessons 22.2 and 22.6). All prices are SYNTHETIC. Money is Decimal USD.
"""
from __future__ import annotations

from dataclasses import dataclass, replace  # noqa: F401  (replace is handy in experiments)
from decimal import Decimal


@dataclass(frozen=True)
class Plan:
    """Defaults are the Lesson 22.2 worked example."""
    mu: float = 2.0                          # tasks/s per replica at the SLO
    headroom: float = 0.7                    # plan peak at most headroom * mu
    par: float = 3.0                         # peak-to-average arrival ratio
    r_min: int = 2                           # redundancy floor
    fixed_usd: Decimal = Decimal(9000)       # per month
    replica_usd: Decimal = Decimal(1825)     # per replica-month
    success: float = 0.999                   # self-hosted success rate
    api_task_usd: Decimal = Decimal("0.002362")  # API spend per task
    api_success: float = 0.999
    month_s: int = 2_592_000                 # Lesson 22.2's month


def mean_rate(tasks: int, plan: Plan) -> float:
    """Average arrivals in tasks/s for `tasks` per month."""
    raise NotImplementedError("HINT: a month has a declared number of seconds")


def replicas(tasks: int, plan: Plan) -> int:
    """max(r_min, ceil(mean_rate * par / (mu * headroom))).

    A load that needs exactly k replicas must give k, not k + 1. Binary floating
    point does not guarantee that; `fractions.Fraction(str(x))` is exact.
    """
    raise NotImplementedError("HINT: peak over usable capacity, then the floor")


def monthly_cost(tasks: int, plan: Plan) -> Decimal:
    """Fixed plus replica cost, USD per month."""
    raise NotImplementedError("HINT: replicas are bought whole")


def utilization(tasks: int, plan: Plan) -> float:
    """Mean load over provisioned SLO capacity (headroom is not part of capacity)."""
    raise NotImplementedError("HINT: average load, not peak load")


def capacity_margin(tasks: int, plan: Plan) -> float:
    """Usable capacity (with headroom) minus peak load, tasks/s. Never negative."""
    raise NotImplementedError("HINT: compare with the peak")


def cps_self(tasks: int, plan: Plan) -> Decimal:
    """Self-hosted USD per successful task."""
    raise NotImplementedError("HINT: divide by successful tasks")


def cps_api(plan: Plan) -> Decimal:
    """API USD per successful task (volume independent)."""
    raise NotImplementedError("HINT: API has its own success rate")


def self_wins(tasks: int, plan: Plan) -> bool:
    """True only if self-hosting is STRICTLY cheaper per successful task."""
    raise NotImplementedError("HINT: compare like with like")


def win_intervals(lo: int, hi: int, plan: Plan) -> list[tuple[int, int]]:
    """Every maximal [first, last] run of integer monthly volumes in [lo, hi] where
    self-hosting wins. Exact to one task, and fast for hi = 1e8 (no task-by-task loop).
    Adjacent runs must be merged.
    """
    raise NotImplementedError("HINT: inside one replica count the cost is constant; what changes?")


def first_win(plan: Plan, hi: int = 100_000_000) -> int | None:
    """Lowest winning monthly volume up to hi, or None."""
    raise NotImplementedError("HINT: you already have every winning run")


def flip_points(winner, lo: float, hi: float, grid: int = 400, tol: float = 1e-6) -> list[float]:
    """Values x in [lo, hi] where the boolean winner(x) changes, ascending.

    Scan `grid` equal steps, then bisect each change to relative tolerance `tol`.
    A winner can flip several times; return all the changes the grid can see.
    """
    raise NotImplementedError("HINT: do not assume there is only one crossing")
