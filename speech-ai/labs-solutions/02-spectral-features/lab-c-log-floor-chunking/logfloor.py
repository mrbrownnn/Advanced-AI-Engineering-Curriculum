"""Reference: log, floors, scaling and PCEN (Lesson 2.4)."""
from __future__ import annotations

import math

import numpy as np

ABS_FLOOR, DROP = 1e-10, 8.0


def log_energy(energy, base="log10"):
    clamped = np.maximum(energy, ABS_FLOOR)
    return np.log10(clamped) if base == "log10" else np.log(clamped)


def scale(log_e, peak=None):
    peak = log_e.max() if peak is None else peak
    return (np.maximum(log_e, peak - DROP) + 4) / 4


def clamped_fraction(log_e, peak=None):
    peak = log_e.max() if peak is None else peak
    return float((log_e < peak - DROP).mean())


def chunks(n_frames, chunk_frames):
    return [slice(a, min(a + chunk_frames, n_frames)) for a in range(0, n_frames, chunk_frames)]


def scale_per_chunk(log_e, chunk_frames):
    return np.concatenate([scale(log_e[:, c]) for c in chunks(log_e.shape[1], chunk_frames)], axis=1)


def smoothing(time_constant_s, sr, hop):
    t = time_constant_s * sr / hop
    return (math.sqrt(1 + 4 * t * t) - 1) / (2 * t * t)


def pcen(energy, s=0.025, alpha=0.98, delta=2.0, r=0.5, eps=1e-6):
    out, m = np.empty_like(energy, dtype=float), energy[:, 0]
    for t in range(energy.shape[1]):
        m = (1 - s) * m + s * energy[:, t]
        out[:, t] = (energy[:, t] / (eps + m) ** alpha + delta) ** r - delta ** r
    return out
