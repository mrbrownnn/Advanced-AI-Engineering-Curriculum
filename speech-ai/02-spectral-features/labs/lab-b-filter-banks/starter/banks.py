"""Mel scales and triangular filter banks (Lesson 2.3). You write this file.

Frequencies are in Hz. The number a scale returns is only meaningful inside that scale.
Every function accepts scalars or numpy arrays where noted. Use numpy only.
"""
from __future__ import annotations

import numpy as np


def hz_to_mel(f, scale: str):
    """f (Hz, scalar or array) to mels. scale is "htk", "kaldi" or "slaney"."""
    raise NotImplementedError("HINT: two of the scales are one curve. The third has a corner at 1 kHz.")


def mel_to_hz(m, scale: str):
    """Inverse of hz_to_mel on the same scale."""
    raise NotImplementedError("HINT: invert each branch. In which unit is the corner now?")


def mel_edges(n_mels: int, fmin: float, fmax: float, scale: str) -> np.ndarray:
    """The n_mels + 2 edge frequencies in Hz, increasing, from fmin to fmax."""
    raise NotImplementedError("HINT: equally spaced, but on which axis?")


def filter_bank(n_mels: int, n_fft: int, sr: int = 16_000, scale: str = "slaney", norm: str | None = "slaney",
                fmin: float = 0.0, fmax: float | None = None, axis: str = "hz") -> np.ndarray:
    """Weights, shape [n_mels, n_fft // 2 + 1]. fmax None means sr / 2.

    Filter i rises from 0 at edge i to 1 at edge i+1 and falls to 0 at edge i+2, evaluated
    at the FFT bin frequencies. Do not rescale so that some bin reaches 1.
    norm "slaney" multiplies filter i by 2 / (edge[i+2] - edge[i]), widths in Hz. None does not.
    axis "hz":  the two sides are straight lines when drawn against Hz
         "mel": the two sides are straight lines when drawn against mels of the same scale
    """
    raise NotImplementedError("HINT: a triangle is the smaller of two lines, cut off at zero.")


def bank_stats(n_mels: int, n_fft: int, sr: int = 16_000, scale: str = "slaney", fmin: float = 0.0,
               fmax: float | None = None) -> dict:
    """Can this FFT grid resolve these filters? Computed on the unnormalized "hz" bank.

    min_peak    the smallest over filters of the filter's largest weight
    empty       filters with no nonzero weight
    single_bin  filters with exactly one nonzero weight
    below_1k    filters whose center edge lies below 1000 Hz
    """
    raise NotImplementedError("HINT: a filter narrower than the bin spacing can fall between two bins.")
