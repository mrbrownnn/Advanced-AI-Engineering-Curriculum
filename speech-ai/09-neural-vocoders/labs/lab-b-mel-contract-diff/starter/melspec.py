"""Mel scales, filterbank and log-mel for any contract (Lesson 9.5). You write the TODOs."""
from __future__ import annotations

import numpy as np

from contract import MelContract


def hz_to_mel(f, scale: str) -> np.ndarray:
    """Vectorized. scale "htk" or "slaney" (15 mel at 1000 Hz)."""
    raise NotImplementedError("HINT: Lesson 9.5 gives both formulas. Slaney changes form at 1 kHz.")


def mel_to_hz(m, scale: str) -> np.ndarray:
    """Exact inverse of hz_to_mel."""
    raise NotImplementedError("HINT: check the round trip on both sides of 1 kHz.")


def band_points(c: MelContract) -> np.ndarray:
    """n_mels + 2 frequencies in Hz: the edges and centres of the triangles.

    Band j rises from point j, peaks at point j + 1 and ends at point j + 2.
    """
    raise NotImplementedError("HINT: equally spaced in mel, not in Hz. What does f_max=None mean?")


def filterbank(c: MelContract) -> np.ndarray:
    """[n_mels, n_fft / 2 + 1]. Triangles are linear in Hz, evaluated at the FFT bin frequencies.

    Peak height 1, or 2 / (upper edge - lower edge) with norm "slaney".
    """
    raise NotImplementedError("HINT: each triangle is min(rising line, falling line), never below 0.")


def log_mel(x: np.ndarray, c: MelContract) -> np.ndarray:
    """[n_mels, frames], natural log. Use contract.stft_power1 for |STFT|."""
    raise NotImplementedError("HINT: where in the chain does `power` act: before or after the filterbank?")
