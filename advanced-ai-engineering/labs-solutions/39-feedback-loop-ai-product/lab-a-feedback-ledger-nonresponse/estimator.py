"""Nonresponse correction with a randomized prompt-for-feedback arm (Lesson 39.2).

`counts` arguments are dicts stratum -> sim.Counts.
"""
from __future__ import annotations

import numpy as np

from sim import Counts


def naive_share(counts) -> float:
    """Share of up among volunteered thumbs, pooled over strata. NaN if there are none."""
    up = sum(c.up for c in counts.values())
    n = up + sum(c.down for c in counts.values())
    return up / n if n else float("nan")


def propensities(c: Counts) -> tuple[float, float]:
    """(r_u, r_d) for one stratum, estimated from the arm only.

    r_u = P(volunteered up | satisfied), r_d = P(volunteered down | unsatisfied).
    Raises ValueError if either estimate is undefined or zero: no weight can be formed.
    """
    sat = c.arm_sat_up + c.arm_sat_quiet
    unsat = c.arm_unsat_down + c.arm_unsat_quiet
    if not c.arm_sat_up or not c.arm_unsat_down:
        raise ValueError("arm too small to estimate both propensities")
    return c.arm_sat_up / sat, c.arm_unsat_down / unsat


def ipw_share(up: float, down: float, r_u: float, r_d: float) -> float:
    """Inverse-propensity-weighted satisfied share. Raises ValueError unless 0 < r <= 1."""
    if not (0 < r_u <= 1 and 0 < r_d <= 1):
        raise ValueError("propensities must be in (0, 1]")
    a, b = up / r_u, down / r_d
    return a / (a + b)


def ipw_estimate(counts) -> float:
    """Satisfied share among all exposures.

    Estimate each stratum with its own propensities, then weight the strata by
    their share of EXPOSURES (not of feedback events).
    """
    total = sum(c.exposures for c in counts.values())
    return sum(c.exposures / total * ipw_share(c.up, c.down, *propensities(c))
               for c in counts.values())


def bootstrap_ci(counts, n_boot: int, rng: np.random.Generator, level: float = 0.95):
    """Percentile bootstrap interval (lo, hi) for ipw_estimate.

    The experimental unit is the exposure. The interval must carry the uncertainty
    of the estimated propensities as well as of the volunteered counts. Draws in
    which some stratum cannot be estimated are skipped.
    """
    cells = {}
    for name, c in counts.items():
        x = [c.arm_sat_up, c.arm_sat_quiet, c.arm_unsat_down, c.arm_unsat_quiet,
             c.up - c.arm_sat_up, c.down - c.arm_unsat_down]
        x.append(c.exposures - sum(x))
        cells[name] = rng.multinomial(c.exposures, np.array(x) / c.exposures, size=n_boot)
    total = sum(c.exposures for c in counts.values())
    est = np.zeros(n_boot)
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, m in cells.items():
            su, sq, ud, uq, ou, od, _ = m.T.astype(float)
            a = (su + ou) / (su / (su + sq))
            b = (ud + od) / (ud / (ud + uq))
            bad = (su == 0) | (ud == 0)
            est += np.where(bad, np.nan, counts[name].exposures / total * a / (a + b))
    q = (1 - level) / 2
    lo, hi = np.nanquantile(est, [q, 1 - q])
    return float(lo), float(hi)
