"""Reference: mel scales, filterbank and log-mel for any contract (Lesson 9.5)."""
from __future__ import annotations

import numpy as np

from contract import MelContract, stft_power1

F_SP, LOG_STEP = 200.0 / 3, np.log(6.4) / 27


def hz_to_mel(f, scale: str) -> np.ndarray:
    f = np.asarray(f, float)
    if scale == "htk":
        return 2595.0 * np.log10(1.0 + f / 700.0)
    return np.where(f < 1000, f / F_SP, 15 + np.log(np.maximum(f, 1000) / 1000) / LOG_STEP)


def mel_to_hz(m, scale: str) -> np.ndarray:
    m = np.asarray(m, float)
    if scale == "htk":
        return 700.0 * (10 ** (m / 2595.0) - 1.0)
    return np.where(m < 15, m * F_SP, 1000 * np.exp(LOG_STEP * (np.maximum(m, 15) - 15)))


def band_points(c: MelContract) -> np.ndarray:
    top = c.sample_rate / 2 if c.f_max is None else c.f_max
    low, high = hz_to_mel([c.f_min, top], c.scale)
    return mel_to_hz(np.linspace(low, high, c.n_mels + 2), c.scale)


def filterbank(c: MelContract) -> np.ndarray:
    points = band_points(c)
    left, centre, right = points[:-2, None], points[1:-1, None], points[2:, None]
    bins = np.arange(c.n_fft // 2 + 1) * c.sample_rate / c.n_fft
    bank = np.maximum(0, np.minimum((bins - left) / (centre - left), (right - bins) / (right - centre)))
    return bank * 2 / (right - left) if c.norm == "slaney" else bank


def log_mel(x: np.ndarray, c: MelContract) -> np.ndarray:
    return np.log(np.maximum(filterbank(c) @ stft_power1(x, c) ** c.power, c.log_floor))
