"""Seeded synthetic experiments with faults you can switch on. All data SYNTHETIC.

Plumbing: you do not need to change this file. Arm 0 is control, arm 1 is treatment,
and the unit of assignment is the user unless a function says otherwise.
"""
from __future__ import annotations

import numpy as np


def experiment(n_per_arm: int, rng, *, tau: float = 0.0, sigma: float = 4.0, rho: float = 0.6,
               coverage: float = 1.0, constant_covariate: bool = False, loss: float = 0.0):
    """(y, x, has_pre, arm), one row per user that reached the logs.

    x is the pre-period value (NaN when has_pre is False). `loss` drops that fraction
    of treatment users, taken from those with the lowest outcomes (a crash that hits
    unhappy sessions).
    """
    n = rng.binomial(2 * n_per_arm, 0.5)
    arm = np.repeat([1, 0], [n, 2 * n_per_arm - n])
    z = rng.standard_normal(arm.size)
    y = tau * arm + sigma * (rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(arm.size))
    x = np.zeros_like(z) + 5.0 if constant_covariate else 5.0 + z
    has_pre = rng.random(arm.size) < coverage
    x = np.where(has_pre, x, np.nan)
    keep = np.ones(arm.size, bool)
    if loss:
        t = np.flatnonzero(arm == 1)
        keep[t[np.argsort(y[t])[: int(loss * t.size)]]] = False
    return y[keep], x[keep], has_pre[keep], arm[keep]


def daily_counts(users_per_day: int, days: int, rng, loss: float = 0.0):
    """(days, 2) array: CUMULATIVE users per arm, design 50/50, after treatment loss."""
    new = rng.multinomial(users_per_day, [0.5, 0.5], size=days)
    new[:, 1] = rng.binomial(new[:, 1], 1 - loss)
    return np.cumsum(new, axis=0)


def responses(users_per_arm: int, rng, tau: float = 0.0):
    """(thumbs_up, responses, arm) per USER. Users differ in volume and in taste."""
    arm = np.repeat([0, 1], users_per_arm)
    den = 1 + rng.negative_binomial(1, 0.08, arm.size)
    taste = rng.beta(2, 5, arm.size)
    num = rng.binomial(den, np.clip(taste + tau * arm, 0, 1))
    return num, den, arm


def novelty(users_per_arm_day: int, days: int, rng, *, lasting=0.05, spike=0.3, half_life=2.0):
    """(y, day_since_first_exposure, arm). Day 0 is a user's first day."""
    n = users_per_arm_day * days * 2
    day = np.tile(np.repeat(np.arange(days), users_per_arm_day), 2)
    arm = np.repeat([0, 1], n // 2)
    effect = lasting + spike * 0.5 ** (day / half_life)
    return effect * arm + rng.standard_normal(n), day, arm


def shared_cache(n_pools: int, users_per_pool: int, rng, *, design: str,
                 tau: float = 0.2, kappa: float = -0.3):
    """(y, pool, arm) per user. Users in one pool share a cache.

    y = tau*arm + kappa*(share of the pool that is treated) + pool effect + noise.
    design "user": each user is randomized. design "pool": whole pools are.
    """
    pool = np.repeat(np.arange(n_pools), users_per_pool)
    if design == "user":
        arm = (rng.random(pool.size) < 0.5).astype(int)
    else:
        arm = (rng.permutation(n_pools) % 2)[pool]
    share = np.bincount(pool, weights=arm) / users_per_pool
    y = tau * arm + kappa * share[pool] + rng.normal(0, 0.1, n_pools)[pool] + rng.standard_normal(pool.size)
    return y, pool, arm


def approval_trade(users_per_arm: int, rng, *, agree_control=0.2, agree_treatment=0.6):
    """(thumbs_up, correct, arm) per user.

    30% of users state a false claim. An answer that agrees is wrong and usually liked;
    an answer that corrects is right and often disliked.
    """
    arm = np.repeat([0, 1], users_per_arm)
    claim = rng.random(arm.size) < 0.3
    agrees = claim & (rng.random(arm.size) < np.where(arm == 1, agree_treatment, agree_control))
    correct = np.where(claim, ~agrees, rng.random(arm.size) < 0.85)
    p_up = np.where(claim, np.where(agrees, 0.8, 0.35), np.where(correct, 0.6, 0.45))
    return (rng.random(arm.size) < p_up).astype(float), correct.astype(float), arm


def trust_panel(n: int, rng, *, accept_wrong: float = 0.4):
    """(accepted, seeded_error) per panel answer."""
    error = rng.random(n) < 0.25
    accepted = rng.random(n) < np.where(error, accept_wrong, 0.9)
    return accepted, error


def timings(n: int, rng, *, streaming: bool, extra_ms: float = 0.0):
    """(first_visible_ms, end_to_end_ms) per response."""
    total = rng.lognormal(np.log(4000), 0.3, n) + extra_ms
    return (rng.lognormal(np.log(400), 0.3, n) if streaming else total), total
