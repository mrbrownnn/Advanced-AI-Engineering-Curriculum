"""Nonresponse correction with a randomized prompt-for-feedback arm (Lesson 39.2).

`counts` arguments are dicts stratum -> sim.Counts.
"""
from __future__ import annotations

import numpy as np

from sim import Counts


def naive_share(counts) -> float:
    """Share of up among volunteered thumbs, pooled over strata. NaN if there are none."""
    raise NotImplementedError("HINT: This is the dashboard number. Only people who acted are in it.")


def propensities(c: Counts) -> tuple[float, float]:
    """(r_u, r_d) for one stratum, estimated from the arm only.

    r_u = P(volunteered up | satisfied), r_d = P(volunteered down | unsatisfied).
    Raises ValueError if either estimate is undefined or zero: no weight can be formed.
    """
    raise NotImplementedError("HINT: Among prompted answers you know who was satisfied. Which of them also volunteered?")


def ipw_share(up: float, down: float, r_u: float, r_d: float) -> float:
    """Inverse-propensity-weighted satisfied share. Raises ValueError unless 0 < r <= 1."""
    raise NotImplementedError("HINT: Lesson 39.2: divide each count by the probability it was observed.")


def ipw_estimate(counts) -> float:
    """Satisfied share among all exposures.

    Estimate each stratum with its own propensities, then weight the strata by
    their share of EXPOSURES (not of feedback events).
    """
    raise NotImplementedError("HINT: Which denominator says how common each stratum is?")


def bootstrap_ci(counts, n_boot: int, rng: np.random.Generator, level: float = 0.95):
    """Percentile bootstrap interval (lo, hi) for ipw_estimate.

    The experimental unit is the exposure. The interval must carry the uncertainty
    of the estimated propensities as well as of the volunteered counts. Draws in
    which some stratum cannot be estimated are skipped.
    """
    raise NotImplementedError("HINT: Resample exposures, then redo the WHOLE pipeline, propensities included.")
