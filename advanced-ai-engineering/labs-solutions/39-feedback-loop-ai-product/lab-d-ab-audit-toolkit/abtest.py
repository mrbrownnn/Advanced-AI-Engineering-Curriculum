"""A/B audit toolkit (Lessons 39.5, 39.6). Arm 0 is control, arm 1 is treatment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Effect:
    effect: float     # treatment mean minus control mean
    se: float
    lo: float         # 95% interval
    hi: float
    theta: float      # CUPED coefficient actually used
    applied: bool     # False when theta is 0
    coverage: float   # share of users with pre-period data


def srm(observed, weights) -> tuple[float, float]:
    """(chi2, p) of the Pearson sample-ratio test.

    Arms with weight 0 are left out of the statistic AND of the degrees of freedom.
    (Compare this with the pinned tool described in Lesson 39.5.) Raises ValueError
    if fewer than two arms have positive weight or there are no users.
    """
    o, w = np.asarray(observed, float), np.asarray(weights, float)
    o, w = o[w > 0], w[w > 0]
    if o.size < 2 or o.sum() <= 0:
        raise ValueError("need two weighted arms and some users")
    e = o.sum() * w / w.sum()
    chi2 = float(((o - e) ** 2 / e).sum())
    return chi2, float(stats.chi2.sf(chi2, o.size - 1))


def first_srm_alarm(cumulative, weights, alpha: float, corrected: bool) -> int | None:
    """Index of the first look (row of `cumulative`) with p < its threshold, else None.

    corrected=False uses `alpha` at every look. corrected=True must keep the chance
    of ANY false alarm over all looks at or below `alpha`.
    """
    level = alpha / len(cumulative) if corrected else alpha
    for i, row in enumerate(cumulative):
        if srm(row, weights)[1] < level:
            return i
    return None


def compute_theta(y, x) -> float:
    """cov(y, x) / var(x) over users pooled across arms. 0.0 if var(x) is (near) zero."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    if x.size < 2 or np.var(x) < 1e-12:
        return 0.0
    return float(np.cov(y, x)[0, 1] / np.var(x, ddof=1))


def cuped(y, x, has_pre, arm) -> Effect:
    """Difference in means on y - theta*x.

    theta is pooled over both arms and estimated on users that have pre-period data.
    A user without it must get no adjustment relative to the average covered user
    (and must not be dropped). Unpaired standard error.
    """
    y, arm, has = np.asarray(y, float), np.asarray(arm), np.asarray(has_pre, bool)
    theta = compute_theta(y[has], np.asarray(x, float)[has])
    if theta:
        x = np.where(has, x, np.mean(np.asarray(x, float)[has]))
        y = y - theta * (x - x.mean())
    a, b = y[arm == 1], y[arm == 0]
    d = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    half = 1.959963984540054 * se
    return Effect(d, se, d - half, d + half, theta, theta != 0.0, float(has.mean()))


def variance_factor(rho: float, coverage: float = 1.0) -> float:
    """Expected CUPED variance relative to unadjusted, under homogeneity."""
    return 1 - coverage * rho ** 2


def sample_size(sigma2: float, delta: float, factor: float = 1.0,
                alpha: float = 0.05, power: float = 0.8) -> int:
    """Users PER ARM for an unpaired two-arm test, rounded up. `factor` is the CUPED factor."""
    if sigma2 <= 0 or delta == 0 or factor <= 0:
        raise ValueError("need positive variance and factor and a nonzero effect")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * z ** 2 * sigma2 * factor / delta ** 2))


def power_at(n_per_arm: int, sigma2: float, delta: float, alpha: float = 0.05) -> float:
    """Normal-approximation power of the unadjusted unpaired test."""
    se = np.sqrt(2 * sigma2 / n_per_arm)
    return float(stats.norm.cdf(abs(delta) / se - stats.norm.ppf(1 - alpha / 2)))


def ratio_stats(num, den) -> tuple[float, float]:
    """(ratio, variance) of sum(num)/sum(den) when USERS are the independent units.

    Delta method on per-user (num, den).
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    r = num.sum() / den.sum()
    resid = num - r * den
    return float(r), float(resid.var(ddof=1) / (num.size * den.mean() ** 2))


def cluster_diff(y, cluster, arm) -> tuple[float, float]:
    """(effect, se) when whole clusters were assigned: compare per-cluster means.

    Each cluster counts once. Also valid for user-level assignment if `cluster` is
    (cluster, arm)-specific, which the caller arranges.
    """
    y, cluster, arm = np.asarray(y, float), np.asarray(cluster), np.asarray(arm)
    means = {0: [], 1: []}
    for c in np.unique(cluster):
        m = cluster == c
        if len(set(arm[m])) != 1:
            raise ValueError("a cluster has users in both arms")
        means[int(arm[m][0])].append(y[m].mean())
    a, b = np.array(means[1]), np.array(means[0])
    return float(a.mean() - b.mean()), float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))


def effect_by_day(y, day, arm) -> np.ndarray:
    """Treatment minus control for each day since first exposure, days 0..max."""
    y, day, arm = np.asarray(y, float), np.asarray(day), np.asarray(arm)
    return np.array([y[(day == d) & (arm == 1)].mean() - y[(day == d) & (arm == 0)].mean()
                     for d in range(int(day.max()) + 1)])


def decide(srm_p: float, srm_threshold: float, primary: Effect, guardrails: dict) -> str:
    """"investigate", "hold" or "ship".

    A sample-ratio alert (p < threshold) comes before any effect. Ship only if the
    primary interval is above 0 and every guardrail passes. `guardrails` maps a name
    to (Effect, margin) for a higher-is-better metric: it passes only if the data
    rule out a loss larger than `margin`.
    """
    if srm_p < srm_threshold:
        return "investigate"
    safe = all(e.lo > -margin for e, margin in guardrails.values())
    return "ship" if primary.lo > 0 and safe else "hold"


def overreliance(accepted, seeded_error) -> float:
    """Share of answers with a seeded error that the user accepted. ValueError if none."""
    accepted, err = np.asarray(accepted, bool), np.asarray(seeded_error, bool)
    if not err.any():
        raise ValueError("no seeded errors")
    return float(accepted[err].mean())


def end_to_end_matched(total_a, total_b, tol_ms: float) -> bool:
    """True if the median end-to-end times differ by at most tol_ms."""
    return bool(abs(np.median(total_a) - np.median(total_b)) <= tol_ms)
