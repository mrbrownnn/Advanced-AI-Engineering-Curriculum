"""Stop rules, ramp gates, looks, session blocks and concurrent control."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wald_bounds(x_can, n_can, x_ctl, n_ctl, alpha: float = 0.05):
    """(diff, lower, upper) for canary minus control success rates, two-sided Wald
    interval. x are success counts (scalars or arrays), n are graded outcomes.
    """
    pc, pk = np.asarray(x_can) / n_can, np.asarray(x_ctl) / n_ctl
    half = norm.ppf(1 - alpha / 2) * np.sqrt(pc * (1 - pc) / n_can + pk * (1 - pk) / n_ctl)
    return pc - pk, pc - pk - half, pc - pk + half


def stop_fires(upper):
    """Zero-drop stop rule: the whole interval is below zero."""
    return upper < 0


def ramp_passes(lower, tau: float):
    """Noninferiority ramp gate: lower >= -tau."""
    return lower >= -tau


def simulate_rates(n_can: int, n_ctl: int, p_can: float, p_ctl: float, tau: float,
                   reps: int, rng) -> tuple[float, float]:
    """(stop rate, ramp-pass rate) at one fixed look. Draws all canary counts first,
    then all control counts.
    """
    x_can = rng.binomial(n_can, p_can, reps)
    x_ctl = rng.binomial(n_ctl, p_ctl, reps)
    _, lower, upper = wald_bounds(x_can, n_can, x_ctl, n_ctl)
    return float(stop_fires(upper).mean()), float(ramp_passes(lower, tau).mean())


def simulate_looks(n_per_look: int, looks: int, p_can: float, p_ctl: float, reps: int,
                   rng, alpha_per_look: float = 0.05) -> float:
    """Fraction of replications in which the stop rule fires at ANY of `looks`
    cumulative looks, each arm gaining n_per_look outcomes per look.
    """
    x_can = rng.binomial(n_per_look, p_can, (reps, looks)).cumsum(axis=1)
    x_ctl = rng.binomial(n_per_look, p_ctl, (reps, looks)).cumsum(axis=1)
    n = n_per_look * np.arange(1, looks + 1)
    _, _, upper = wald_bounds(x_can, n, x_ctl, n, alpha_per_look)
    return float(stop_fires(upper).any(axis=1).mean())


def row_bounds(can_counts, ctl_counts, m: int, alpha: float = 0.05):
    """(diff, lower, upper) treating every request as independent. counts have shape
    (..., sessions) and hold successes out of m requests.
    """
    can, ctl = np.asarray(can_counts), np.asarray(ctl_counts)
    return wald_bounds(can.sum(-1), m * can.shape[-1], ctl.sum(-1), m * ctl.shape[-1], alpha)


def session_bounds(can_counts, ctl_counts, m: int, alpha: float = 0.05):
    """(diff, lower, upper) with one value (success rate) per session. Normal
    interval with each arm's sample variance (ddof=1) over sessions.
    """
    can, ctl = np.asarray(can_counts) / m, np.asarray(ctl_counts) / m
    diff = can.mean(-1) - ctl.mean(-1)
    se = np.sqrt(can.var(-1, ddof=1) / can.shape[-1] + ctl.var(-1, ddof=1) / ctl.shape[-1])
    half = norm.ppf(1 - alpha / 2) * se
    return diff, diff - half, diff + half


def compare_log(rows: list[dict]) -> dict:
    """{"before_after": canary rate during rollout minus control rate before it,
        "concurrent": canary minus control, both during the rollout}.
    """
    def rate(period, arm):
        v = [r["passed"] for r in rows if r["period"] == period and r["arm"] == arm]
        return sum(v) / len(v)

    canary = rate("during", "canary")
    return {"before_after": canary - rate("before", "control"),
            "concurrent": canary - rate("during", "control")}
