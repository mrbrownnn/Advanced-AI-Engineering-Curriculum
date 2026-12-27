"""RTF, capacity, lag slope and diagnosis (Lesson 11.4). Reference."""
from __future__ import annotations

import math

import numpy as np


def stream_rtf(te, td, chunk_s, active_share=1.0):
    return active_share * (te + td) / chunk_s


def max_streams(rtf, u_max=0.8):
    return math.floor(u_max / rtf + 1e-9)


def reprocessed_audio(chunk_s, updates):
    return chunk_s * updates * (updates + 1) / 2


def predicted_slope(total_rtf):
    return max(0.0, total_rtf - 1.0)


def fit_slope(times, lags):
    t, y = np.asarray(times, float), np.asarray(lags, float)
    t = t - t.mean()
    return float((t * (y - y.mean())).sum() / (t * t).sum())


def service_growth(done):
    s = [d.job.service for d in sorted(done, key=lambda d: d.job.ready)]
    q = len(s) // 4
    return float(np.mean(s[-q:]) / np.mean(s[:q]))


def diagnose(alone, loaded, growth_limit=1.3, slope_limit=0.005):
    if service_growth(alone) > growth_limit:
        return "leak"
    if fit_slope([d.job.ready for d in loaded], [d.lag for d in loaded]) > slope_limit:
        return "saturation"
    return "healthy"
