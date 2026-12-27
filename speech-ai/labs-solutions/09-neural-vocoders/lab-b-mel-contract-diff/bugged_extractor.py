"""Feature service for a TTS stack that hosts several vocoders. Uses your filterbank from melspec.py.

Building a filterbank costs more than one utterance's STFT, so matrices are kept between calls.
"""
from __future__ import annotations

import numpy as np

from contract import MelContract, stft_power1
from melspec import filterbank


class MelExtractor:
    def __init__(self):
        self._basis = {}
        self.builds = 0                # matrices built so far; a health metric

    def _filterbank(self, c: MelContract) -> np.ndarray:
        key = c                        # every field can matter, so the whole contract is the key
        if key not in self._basis:
            self._basis[key] = filterbank(c)
            self.builds += 1
        return self._basis[key]

    def __call__(self, x: np.ndarray, c: MelContract) -> np.ndarray:
        """Log-mel [n_mels, frames] of waveform x under contract c."""
        mel = self._filterbank(c) @ stft_power1(x, c) ** c.power
        return np.log(np.maximum(mel, c.log_floor))
