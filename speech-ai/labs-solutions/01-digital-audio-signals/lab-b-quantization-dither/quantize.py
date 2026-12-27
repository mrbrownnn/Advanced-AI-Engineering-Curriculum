"""Quantization, dither, and the noise they add (Lesson 1.2). You write the TODOs.

Full scale is [-1, 1). Waveforms are float64 arrays of shape [samples].
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal


def step(bits: int) -> float:
    """The quantization step q for `bits`-bit signed PCM."""
    return 2.0 ** (1 - bits)


def sqnr_formula_db(bits: int) -> float:
    """Predicted SQNR of a full-scale sine, in dB, without rounding the constants."""
    return 10 * math.log10(1.5) + 20 * bits * math.log10(2)


def noise_floor_dbfs(bits: int, dither: str | None = None) -> float:
    """RMS of the total rounding error in dBFS under the uniform-error model.

    dither: None, "rpdf", or "tpdf". Dither noise adds to the rounding noise.
    """
    return 10 * math.log10(step(bits) ** 2 / 12 * {None: 1, "rpdf": 2, "tpdf": 3}[dither])


def quantize(x: np.ndarray, bits: int, dither: str | None = None, rng=None) -> np.ndarray:
    """Round x to the `bits`-bit grid and return floats on that grid.

    Add dither before rounding: "rpdf" is one uniform variable of width q centred on 0, and
    "tpdf" is the sum of two independent ones. rng is a numpy Generator, needed for dither.
    Saturate at the largest and smallest code. The two are not symmetric.
    """
    q = step(bits)
    y = np.asarray(x, dtype=float) / q
    for _ in range({None: 0, "rpdf": 1, "tpdf": 2}[dither]):
        y = y + rng.uniform(-0.5, 0.5, y.shape)
    half = 2 ** (bits - 1)
    return np.clip(np.round(y), -half, half - 1) * q


def sqnr_db(x: np.ndarray, y: np.ndarray) -> float:
    """Measured signal power over error power, in dB. The error is y - x. inf if they are equal."""
    noise = np.mean((y - x) ** 2)
    return float("inf") if noise == 0 else float(10 * np.log10(np.mean(x ** 2) / noise))


def flatness(error: np.ndarray) -> float:
    """Spectral flatness in [0, 1]: geometric mean over arithmetic mean of the power spectrum.

    Use a Welch estimate with 1024-sample segments and drop the first two and the last bin.
    White noise gives almost 1. A few harmonic lines give a value near 0. Add 1e-30 to every
    bin before the logarithm, so that empty bins stay finite.
    """
    p = signal.welch(error, nperseg=1024)[1][2:-1] + 1e-30
    return float(np.exp(np.mean(np.log(p))) / np.mean(p))
