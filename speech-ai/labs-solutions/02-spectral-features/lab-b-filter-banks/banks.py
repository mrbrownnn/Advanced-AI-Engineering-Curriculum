"""Reference: mel scales and triangular filter banks (Lesson 2.3)."""
from __future__ import annotations

import numpy as np

F_SP, LOGSTEP = 200 / 3, np.log(6.4) / 27


def hz_to_mel(f, scale):
    f = np.asarray(f, dtype=float)
    if scale == "htk":
        return 2595 * np.log10(1 + f / 700)
    if scale == "kaldi":
        return 1127 * np.log(1 + f / 700)
    if scale == "slaney":
        return np.where(f < 1000, f / F_SP, 1000 / F_SP + np.log(np.maximum(f, 1000) / 1000) / LOGSTEP)
    raise ValueError(scale)


def mel_to_hz(m, scale):
    m = np.asarray(m, dtype=float)
    if scale == "htk":
        return 700 * (10 ** (m / 2595) - 1)
    if scale == "kaldi":
        return 700 * (np.exp(m / 1127) - 1)
    if scale == "slaney":
        return np.where(m < 15, m * F_SP, 1000 * np.exp(LOGSTEP * (np.maximum(m, 15) - 15)))
    raise ValueError(scale)


def mel_edges(n_mels, fmin, fmax, scale):
    low, high = hz_to_mel(fmin, scale), hz_to_mel(fmax, scale)
    return mel_to_hz(np.linspace(low, high, n_mels + 2), scale)


def filter_bank(n_mels, n_fft, sr=16_000, scale="slaney", norm="slaney", fmin=0.0, fmax=None, axis="hz"):
    edges = mel_edges(n_mels, fmin, sr / 2 if fmax is None else fmax, scale)
    grid = np.arange(n_fft // 2 + 1) * sr / n_fft
    x, e = (grid, edges) if axis == "hz" else (hz_to_mel(grid, scale), hz_to_mel(edges, scale))
    lo, mid, hi = e[:-2, None], e[1:-1, None], e[2:, None]
    bank = np.maximum(0, np.minimum((x - lo) / (mid - lo), (hi - x) / (hi - mid)))
    if norm == "slaney":
        bank *= 2 / (edges[2:] - edges[:-2])[:, None]
    return bank


def bank_stats(n_mels, n_fft, sr=16_000, scale="slaney", fmin=0.0, fmax=None):
    bank = filter_bank(n_mels, n_fft, sr, scale, None, fmin, fmax)
    centers = mel_edges(n_mels, fmin, sr / 2 if fmax is None else fmax, scale)[1:-1]
    return {"min_peak": float(bank.max(axis=1).min()), "empty": int((bank.max(axis=1) == 0).sum()),
            "single_bin": int(((bank > 0).sum(axis=1) == 1).sum()), "below_1k": int((centers < 1000).sum())}
