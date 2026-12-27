"""Gated loudness after ITU-R BS.1770 for one channel (Lesson 1.5). You write the TODOs.

x is a float waveform, full scale 1.0, shape [samples]. Loudness is in LUFS (= LKFS).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

BLOCK_S, HOP_S = 0.400, 0.100       # 75% overlap
ABS_GATE, REL_GATE, OFFSET = -70.0, -10.0, -0.691


def k_filters(fs: int, kind: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two K-weighting biquads as (b, a) pairs. Provided.

    kind "designed": a 4 dB high shelf at 1500 Hz and a 38 Hz high pass, designed for fs with
    the usual audio-EQ biquad formulas. Lesson 1.5 names these values for pyloudnorm.
    kind "table": fixed coefficients for 48 kHz as commonly tabulated for BS.1770. They are not
    quoted in the README: compare them with Annex 1 of the PDF. They ignore fs.
    """
    if kind == "table":
        return [(np.array([1.53512485958697, -2.69169618940638, 1.19839281085285]),
                 np.array([1.0, -1.69065929318241, 0.73248077421585])),
                (np.array([1.0, -2.0, 1.0]), np.array([1.0, -1.99004745483398, 0.99007225036621]))]
    if kind != "designed":
        raise ValueError(kind)
    A, w = 10 ** (4.0 / 40), 2 * math.pi * 1500 / fs
    c, alpha = math.cos(w), math.sin(w) / (2 / math.sqrt(2))
    s = 2 * math.sqrt(A) * alpha
    shelf = (np.array([A * ((A + 1) + (A - 1) * c + s), -2 * A * ((A - 1) + (A + 1) * c),
                       A * ((A + 1) + (A - 1) * c - s)]),
             np.array([(A + 1) - (A - 1) * c + s, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - s]))
    w = 2 * math.pi * 38 / fs
    c, alpha = math.cos(w), math.sin(w) / (2 * 0.5)
    high = (np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2]), np.array([1 + alpha, -2 * c, 1 - alpha]))
    return [shelf, high]


def block_mean_squares(x: np.ndarray, fs: int) -> np.ndarray:
    """Mean square of each 400 ms block, hop 100 ms. A tail that does not fill a block is dropped."""
    raise NotImplementedError("HINT: how many full blocks fit? Lesson 1.5 counts 97 in 10 s.")


def loudness_of(z: np.ndarray) -> float:
    """Loudness of a set of blocks from their K-weighted mean squares z. -inf if empty or silent."""
    raise NotImplementedError("HINT: average energies, never dB values.")


def gated_loudness(z: np.ndarray) -> float:
    """Integrated loudness from block mean squares: absolute gate, relative gate, energy mean.

    Both gates keep blocks strictly above their threshold. -inf if no block survives.
    """
    raise NotImplementedError("HINT: the second threshold comes from the blocks that passed the first.")


def integrated_lufs(x: np.ndarray, fs: int, kind: str = "designed") -> float:
    """Gated loudness of a waveform.

    Raise TypeError if x is not floating point, and ValueError if it is shorter than one
    block. A silent failure here would become a wrong gain later.
    """
    raise NotImplementedError("HINT: check the input, apply both filters in order, then use your block functions.")


def rms_dbfs(x: np.ndarray) -> float:
    """Ungated RMS in dBFS. -inf for silence."""
    raise NotImplementedError("HINT: no filter and no gate here.")


def true_peak_dbtp(x: np.ndarray) -> float:
    """Peak in dB after 4x oversampling (scipy.signal.resample_poly), and never below the sample peak.

    -inf for silence. This estimates the peak of the continuous signal between the samples.
    """
    raise NotImplementedError("HINT: the largest value of a sampled sine can miss the crest.")
