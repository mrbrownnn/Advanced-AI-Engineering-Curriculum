"""Quantization, dither, and the noise they add (Lesson 1.2). You write the TODOs.

Full scale is [-1, 1). Waveforms are float64 arrays of shape [samples].
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal


def step(bits: int) -> float:
    """The quantization step q for `bits`-bit signed PCM."""
    raise NotImplementedError("HINT: how many codes cover the range from -1 to 1?")


def sqnr_formula_db(bits: int) -> float:
    """Predicted SQNR of a full-scale sine, in dB, without rounding the constants."""
    raise NotImplementedError("HINT: Lesson 1.2, step 4 of the derivation.")


def noise_floor_dbfs(bits: int, dither: str | None = None) -> float:
    """RMS of the total rounding error in dBFS under the uniform-error model.

    dither: None, "rpdf", or "tpdf". Dither noise adds to the rounding noise.
    """
    raise NotImplementedError("HINT: variances add. How many units of q^2/12 are there in each case?")


def quantize(x: np.ndarray, bits: int, dither: str | None = None, rng=None) -> np.ndarray:
    """Round x to the `bits`-bit grid and return floats on that grid.

    Add dither before rounding: "rpdf" is one uniform variable of width q centred on 0, and
    "tpdf" is the sum of two independent ones. rng is a numpy Generator, needed for dither.
    Saturate at the largest and smallest code. The two are not symmetric.
    """
    raise NotImplementedError("HINT: work in units of q, then the codes are integers from -2^(N-1) to 2^(N-1) - 1.")


def sqnr_db(x: np.ndarray, y: np.ndarray) -> float:
    """Measured signal power over error power, in dB. The error is y - x. inf if they are equal."""
    raise NotImplementedError("HINT: two mean squares and one logarithm.")


def flatness(error: np.ndarray) -> float:
    """Spectral flatness in [0, 1]: geometric mean over arithmetic mean of the power spectrum.

    Use a Welch estimate with 1024-sample segments and drop the first two and the last bin.
    White noise gives almost 1. A few harmonic lines give a value near 0. Add 1e-30 to every
    bin before the logarithm, so that empty bins stay finite.
    """
    raise NotImplementedError("HINT: the geometric mean is the exponential of a mean logarithm.")
