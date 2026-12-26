"""Simulated online validation: assignment, integrity checks, effect, rollout gate."""
from __future__ import annotations


import numpy as np


def assign(unit_id: str, salt: str) -> str:
    """"A" or "B", about half each, stable for a (unit_id, salt) pair across processes."""
    raise NotImplementedError("HINT: Python's hash() changes between processes.")


def mixed_exposure(exposures) -> float:
    """exposures: iterable of (user_id, arm). Fraction of users who saw both arms."""
    raise NotImplementedError("HINT: which users saw both systems?")


def srm_p_value(n_a: int, n_b: int, share_a: float = 0.5) -> float:
    """Sample-ratio mismatch: chi-square goodness-of-fit p-value of the observed unit
    counts against the designed share of A."""
    raise NotImplementedError("HINT: are the observed counts compatible with the designed split?")


def arm_difference(a_values, b_values, alpha: float = 0.05):
    """(mean_b - mean_a, low, high): Welch t interval for two independent arms, one
    value per assigned unit."""
    raise NotImplementedError("HINT: different users in each arm: not a paired test.")


def rollout_decision(offline: str, online_interval, srm_p: float, violations: int,
                     tau: float, srm_alpha: float = 0.001) -> str:
    """offline is "RELEASE", "HOLD" or "INCONCLUSIVE"; online_interval is (low, high)
    of B - A, larger is better. First matching rule wins:
      "ROLLBACK"  violations > 0 (a hard constraint outranks everything)
      "INVALID"   srm_p < srm_alpha: the experiment cannot be read either way
      "ROLLBACK"  high < -tau
      "PROMOTE"   offline is "RELEASE" and low >= -tau
      "HOLD"      otherwise
    """
    raise NotImplementedError("HINT: apply the rules in the listed order.")
