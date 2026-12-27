"""Reference: the Fourier head and the Snake activation (Lesson 9.6)."""
from __future__ import annotations

import numpy as np


def split_head(raw: np.ndarray, clip: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    log_mag, phase = np.split(raw, 2, axis=0)
    return np.minimum(np.exp(log_mag), clip), phase


def inverse_stft(magnitude: np.ndarray, phase: np.ndarray, hop: int, trim: str) -> np.ndarray:
    n_fft, frames = 2 * (len(magnitude) - 1), magnitude.shape[1]
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    pieces = np.fft.irfft(magnitude * np.exp(1j * phase), n_fft, axis=0).T * w
    out, envelope = np.zeros((2, (frames - 1) * hop + n_fft))
    for i, piece in enumerate(pieces):
        out[i * hop:i * hop + n_fft] += piece
        envelope[i * hop:i * hop + n_fft] += w ** 2
    cut = n_fft // 2 if trim == "center" else (n_fft - hop) // 2
    keep = slice(cut, len(out) - cut)
    if not (envelope[keep] > 1e-11).all():
        raise ValueError("window envelope reaches zero: hop too large for this window")
    return out[keep] / envelope[keep]


def values_per_second(n_fft: int, hop: int, sample_rate: int) -> float:
    return (n_fft + 2) * sample_rate / hop


def snake(x, alpha, beta=None):
    return x + np.sin(alpha * x) ** 2 / (alpha if beta is None else beta)
