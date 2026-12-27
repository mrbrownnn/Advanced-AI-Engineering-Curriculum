"""Objective proxies for Lab C. Not part of any exercise. A proxy is not a listening score."""
from __future__ import annotations

import numpy as np


def track_f0(x: np.ndarray, centres: np.ndarray, sample_rate: int, low: float = 70, high: float = 640,
             width: int = 1024, threshold: float = 0.6) -> np.ndarray:
    """f0 in Hz at each centre (sample index), 0 where the frame looks unvoiced. Autocorrelation based."""
    x = np.pad(x, width)
    frames = x[(np.asarray(centres, int) + width // 2)[:, None] + np.arange(width)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = (frames ** 2).mean(axis=1)
    w = np.hanning(width)
    n = 2 * width
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames * w, n)) ** 2)[:, :width]
    ac /= np.fft.irfft(np.abs(np.fft.rfft(w, n)) ** 2)[:width].clip(1e-3)       # undo the window's own slope
    ac /= ac[:, :1] + 1e-12
    lags = np.arange(int(sample_rate / high), int(sample_rate / low))
    out = np.zeros(len(frames))
    for i, row in enumerate(ac):
        r = row[lags]
        peaks = np.flatnonzero((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:])) + 1
        if energy[i] < 1e-6 or not len(peaks) or r[peaks].max() < threshold:
            continue
        p = peaks[np.argmax(r[peaks] > 0.9 * r[peaks].max())]                    # shortest strong period
        a, b, c = r[p - 1: p + 2]
        out[i] = sample_rate / (lags[p] + 0.5 * (a - c) / (a - 2 * b + c))
    return out


def spectral_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Mean |log magnitude difference| in nats over three STFT sizes. Uses no mel, so no contract."""
    n, total = min(len(x), len(y)), 0.0
    for size in (512, 1024, 2048):
        w = np.hanning(size)
        a, b = (np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(s[:n], size)[::size // 4] * w))
                for s in (x, y))
        total += np.abs(np.log(np.maximum(a, 1e-2)) - np.log(np.maximum(b, 1e-2))).mean()
    return total / 3
