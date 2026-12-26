"""Audit gap, stopping rule, and the over-optimization curve (Lesson 27.4). Reference."""
from __future__ import annotations

import math

import numpy as np


def gap_interval(train_pass, audit_pass, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    d = np.asarray(train_pass, float) - np.asarray(audit_pass, float)
    boot = np.random.default_rng(seed).choice(d, (n_boot, len(d))).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def stop_and_rollback(steps, gaps, margin: float) -> tuple[int | None, int | None]:
    good = None
    for step, (_, low, _) in zip(steps, gaps):
        if low > margin:
            return step, good
        good = step
    return None, good


def rl_peak(alpha: float, beta: float) -> tuple[float, float]:
    d = math.exp(alpha / beta - 1)
    return d, d * (alpha - beta * math.log(d))


def bon_kl(n: int) -> float:
    return math.log(n) - (n - 1) / n


def fit_rl_form(d, gain) -> dict:
    d, gain = np.asarray(d, float), np.asarray(gain, float)
    keep = d > 0
    d, gain = d[keep], gain[keep]
    x = np.stack([d, -d * np.log(d)], axis=1)
    coef, *_ = np.linalg.lstsq(x, gain, rcond=None)
    rss, tss = float(((gain - x @ coef) ** 2).sum()), float(((gain - gain.mean()) ** 2).sum())
    return {"alpha": float(coef[0]), "beta": float(coef[1]), "r2": 1 - rss / tss, "rmse": (rss / len(d)) ** 0.5}
