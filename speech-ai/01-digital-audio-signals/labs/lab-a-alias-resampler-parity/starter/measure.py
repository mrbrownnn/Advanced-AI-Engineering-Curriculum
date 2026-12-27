"""Measure a resampler from its output, without looking at its parameters. You write the TODOs."""
from __future__ import annotations

import numpy as np


def tone_level_db(y: np.ndarray, freq: float, fs: float) -> float:
    """Level of the component at freq, in dB relative to a tone of amplitude 1.

    Correlate a Hann-windowed y with a complex exponential, so that a tone of amplitude A gives
    20 log10(A) for any phase, even if freq is not an FFT bin. Expects 0 < freq < fs/2.
    Floor the amplitude at 1e-10 (-200 dB).
    """
    raise NotImplementedError("HINT: a real tone splits its amplitude over two frequencies, and the window has a "
                              "gain too.")


def edge_hz(freqs, levels_db, drop_db: float = 6.0) -> float:
    """Lowest frequency where the response first falls drop_db below levels_db[0].

    freqs increase. Interpolate linearly between the two grid points around the crossing.
    Return nan if the response never falls that far.
    """
    raise NotImplementedError("HINT: walk up the grid to the first crossing. Later ripples do not count.")


def max_abs_diff(a: np.ndarray, b: np.ndarray, skip: int = 0) -> float:
    """Largest |a - b| after dropping `skip` samples at both ends. Shapes must match, else ValueError."""
    raise NotImplementedError("HINT: raise on different shapes. Broadcasting would hide the problem.")
