"""Stop rules, ramp gates, looks, session blocks and concurrent control."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wald_bounds(x_can, n_can, x_ctl, n_ctl, alpha: float = 0.05):
    """(diff, lower, upper) for canary minus control success rates, two-sided Wald
    interval. x are success counts (scalars or arrays), n are graded outcomes.
    """
    raise NotImplementedError("HINT: binomial variance per arm")


def stop_fires(upper):
    """Zero-drop stop rule: the whole interval is below zero."""
    raise NotImplementedError("HINT: which bound must be below zero?")


def ramp_passes(lower, tau: float):
    """Noninferiority ramp gate: lower >= -tau."""
    raise NotImplementedError("HINT: Lesson 17.2 gate on the lower bound")


def simulate_rates(n_can: int, n_ctl: int, p_can: float, p_ctl: float, tau: float,
                   reps: int, rng) -> tuple[float, float]:
    """(stop rate, ramp-pass rate) at one fixed look. Draws all canary counts first,
    then all control counts.
    """
    raise NotImplementedError("HINT: one draw per arm per replication")


def simulate_looks(n_per_look: int, looks: int, p_can: float, p_ctl: float, reps: int,
                   rng, alpha_per_look: float = 0.05) -> float:
    """Fraction of replications in which the stop rule fires at ANY of `looks`
    cumulative looks, each arm gaining n_per_look outcomes per look.
    """
    raise NotImplementedError("HINT: outcomes accumulate; stopping once is enough")


def row_bounds(can_counts, ctl_counts, m: int, alpha: float = 0.05):
    """(diff, lower, upper) treating every request as independent. counts have shape
    (..., sessions) and hold successes out of m requests.
    """
    raise NotImplementedError("HINT: pool all requests")


def session_bounds(can_counts, ctl_counts, m: int, alpha: float = 0.05):
    """(diff, lower, upper) with one value (success rate) per session. Normal
    interval with each arm's sample variance (ddof=1) over sessions.
    """
    raise NotImplementedError("HINT: one number per session, then compare the two sets")


def compare_log(rows: list[dict]) -> dict:
    """{"before_after": canary rate during rollout minus control rate before it,
        "concurrent": canary minus control, both during the rollout}.
    """
    raise NotImplementedError("HINT: which two groups saw the same traffic?")
