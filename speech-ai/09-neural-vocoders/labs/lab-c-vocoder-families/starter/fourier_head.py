"""The Fourier head and the Snake activation (Lesson 9.6). You write the TODOs."""
from __future__ import annotations

import numpy as np


def split_head(raw: np.ndarray, clip: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """raw [n_fft + 2, frames] -> (magnitude, phase), each [n_fft / 2 + 1, frames].

    First half: log magnitude; the magnitude is limited to `clip`. Second half: phase in radians.
    """
    raise NotImplementedError("HINT: exponentiate, then limit. The phase needs no wrapping.")


def inverse_stft(magnitude: np.ndarray, phase: np.ndarray, hop: int, trim: str) -> np.ndarray:
    """Overlap-add inverse STFT with a periodic Hann window of n_fft samples.

    Window each inverse FFT, add at multiples of hop, divide by the summed SQUARED window.
    trim "same" cuts (n_fft - hop) / 2 samples per side, "center" cuts n_fft / 2.
    Raise ValueError when the summed squared window is not above 1e-11 everywhere in the kept part.
    """
    raise NotImplementedError("HINT: analysis used the window once, synthesis uses it again: hence the square.")


def values_per_second(n_fft: int, hop: int, sample_rate: int) -> float:
    """Numbers the head must emit for one second of audio."""
    raise NotImplementedError("HINT: a magnitude and a phase per one-sided bin, per frame.")


def snake(x, alpha, beta=None):
    """x + sin^2(alpha x) / beta. Plain Snake when beta is None: the divisor is alpha."""
    raise NotImplementedError("HINT: alpha sets the period, the divisor sets the amplitude.")
