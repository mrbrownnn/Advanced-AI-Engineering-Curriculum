"""Streaming log-mel features that end up equal to the offline ones.

The offline contract measures the relative floor from the loudest value of the whole input.
A stream has not heard the whole input yet. So push() returns provisional features, using
the loudest value so far, and finish() returns the final matrix once the input has ended.
Frames that were already floored need no second look at the audio: the peak can only rise,
and flooring again at a higher level gives the same result as flooring once at that level.
"""
from __future__ import annotations

import numpy as np

from logfloor import DROP, log_energy


class StreamingFeatures:
    def __init__(self):
        self.peak = -np.inf      # loudest log10 energy heard so far
        self.floored = []        # log energies after the floor that applied on arrival
        self.frames = 0

    def push(self, energy: np.ndarray) -> np.ndarray:
        """Take mel energies [bins, new frames]; return provisional features for them."""
        log_e = log_energy(energy)
        self.peak = max(self.peak, float(log_e.max()))
        self.floored.append(np.maximum(log_e, self.peak - DROP))
        self.frames += energy.shape[1]
        return (self.floored[-1] + 4) / 4

    def finish(self) -> np.ndarray:
        """Features of the whole input, [bins, all frames]."""
        whole = np.concatenate(self.floored, axis=1)
        return (np.maximum(whole, self.peak - DROP) + 4) / 4
