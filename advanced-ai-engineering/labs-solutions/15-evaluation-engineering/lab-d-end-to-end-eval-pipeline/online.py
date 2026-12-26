"""Simulated online validation: assignment, integrity checks, effect, rollout gate."""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import stats


def assign(unit_id: str, salt: str) -> str:
    """"A" or "B", about half each, stable for a (unit_id, salt) pair across processes."""
    return "AB"[hashlib.sha256(f"{salt}:{unit_id}".encode()).digest()[0] & 1]


def mixed_exposure(exposures) -> float:
    """exposures: iterable of (user_id, arm). Fraction of users who saw both arms."""
    seen = {}
    for user, arm in exposures:
        seen.setdefault(user, set()).add(arm)
    return sum(len(v) > 1 for v in seen.values()) / len(seen)


def srm_p_value(n_a: int, n_b: int, share_a: float = 0.5) -> float:
    """Sample-ratio mismatch: chi-square goodness-of-fit p-value of the observed unit
    counts against the designed share of A."""
    n = n_a + n_b
    return float(stats.chisquare([n_a, n_b], [n * share_a, n * (1 - share_a)]).pvalue)


def arm_difference(a_values, b_values, alpha: float = 0.05):
    """(mean_b - mean_a, low, high): Welch t interval for two independent arms, one
    value per assigned unit."""
    a, b = np.asarray(a_values, float), np.asarray(b_values, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff = float(b.mean() - a.mean())
    if va + vb == 0:
        return diff, diff, diff
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = float(stats.t.ppf(1 - alpha / 2, df) * np.sqrt(va + vb))
    return diff, diff - half, diff + half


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
    low, high = online_interval
    if violations > 0:
        return "ROLLBACK"
    if srm_p < srm_alpha:
        return "INVALID"
    if high < -tau:
        return "ROLLBACK"
    return "PROMOTE" if offline == "RELEASE" and low >= -tau else "HOLD"
