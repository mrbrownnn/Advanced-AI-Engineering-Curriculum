"""Path, schedules, guidance, and the Euler sampler (Lessons 8.6-8.7)."""
from __future__ import annotations

import numpy as np


def cfm_pair(x0, x1, t, sigma_min=0.0):
    return (1 - (1 - sigma_min) * t) * x0 + t * x1, x1 - (1 - sigma_min) * x0


def sway(t, coef):
    t = np.asarray(t, float)
    return t + coef * (np.cos(np.pi / 2 * t) - 1 + t)


def schedule(steps, sway_coef=None, table=None):
    if table and steps in table:
        t = np.array(table[steps], float) / 32
    else:
        t = np.linspace(0, 1, steps + 1)
    return t if sway_coef is None else sway(t, sway_coef)


def guided(v_cond, v_uncond, strength):
    return v_cond + (v_cond - v_uncond) * strength


def sample(velocity, x0, grid, strength=0.0, guide_first=True):
    x, predictions = np.array(x0, float), 0
    for k, (t, end) in enumerate(zip(grid[:-1], grid[1:])):
        v = velocity(x, t, True)
        predictions += 1
        if strength >= 1e-5 and (guide_first or k > 0):
            v = guided(v, velocity(x, t, False), strength)
            predictions += 1
        x = x + (end - t) * v
    return x, predictions


def compute_seconds(rtf, audio_seconds):
    return rtf * audio_seconds


def paired_change(a, b, groups):
    diff, groups = np.asarray(a, float) - np.asarray(b, float), np.asarray(groups)
    means = np.array([diff[groups == g].mean() for g in np.unique(groups)])
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(len(means)))
