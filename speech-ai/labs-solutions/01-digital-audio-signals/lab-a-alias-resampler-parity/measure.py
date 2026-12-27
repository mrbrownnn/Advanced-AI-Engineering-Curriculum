"""Measure a resampler from its output, without looking at its parameters. You write the TODOs."""
from __future__ import annotations

import numpy as np


def tone_level_db(y: np.ndarray, freq: float, fs: float) -> float:
    """Level of the component at freq, in dB relative to a tone of amplitude 1.

    Correlate a Hann-windowed y with a complex exponential, so that a tone of amplitude A gives
    20 log10(A) for any phase, even if freq is not an FFT bin. Expects 0 < freq < fs/2.
    Floor the amplitude at 1e-10 (-200 dB).
    """
    w = np.hanning(len(y))
    amp = 2 * abs(np.sum(w * y * np.exp(-2j * np.pi * freq * np.arange(len(y)) / fs))) / w.sum()
    return float(20 * np.log10(max(amp, 1e-10)))


def edge_hz(freqs, levels_db, drop_db: float = 6.0) -> float:
    """Lowest frequency where the response first falls drop_db below levels_db[0].

    freqs increase. Interpolate linearly between the two grid points around the crossing.
    Return nan if the response never falls that far.
    """
    target = levels_db[0] - drop_db
    for i in range(1, len(freqs)):
        a, b = levels_db[i - 1], levels_db[i]
        if b <= target:
            return float(freqs[i - 1] + (freqs[i] - freqs[i - 1]) * (a - target) / (a - b))
    return float("nan")


def max_abs_diff(a: np.ndarray, b: np.ndarray, skip: int = 0) -> float:
    """Largest |a - b| after dropping `skip` samples at both ends. Shapes must match, else ValueError."""
    if a.shape != b.shape:
        raise ValueError(f"cannot compare {a.shape} with {b.shape}")
    d = np.abs(a - b)
    return float(d[skip:len(d) - skip].max())
