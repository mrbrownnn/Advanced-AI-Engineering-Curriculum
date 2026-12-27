"""Echo cancellation with the playback signal as reference (Lesson 13.4). You write `process`."""
from __future__ import annotations

import numpy as np


class EchoCanceller:
    """A block NLMS filter. It learns the room and subtracts the echo it predicts.

    Per block of B samples, with the last B + taps - 1 reference samples:

        X  [B, taps]   row i holds the reference at sample i, i-1, ..., i-taps+1
        e = mic - X w                                    (this is the output)
        w += mu * X^T (X X^T + eps I)^-1 e               (only when `adapt` allows it)

    The output uses the weights from BEFORE the update.
    """

    def __init__(self, taps: int = 256, block: int = 32, mu: float = 0.5, eps: float = 1e-2,
                 double_talk_ratio: float | None = 1.0):
        self.taps, self.block, self.mu, self.eps = taps, block, mu, eps
        self.double_talk_ratio = double_talk_ratio
        self.w = np.zeros(taps)
        self.history = np.zeros(taps - 1)            # newest reference samples, oldest first

    def adapt(self, reference: np.ndarray, mic: np.ndarray) -> bool:
        """Geigel rule: learn only while the mic can be explained by the echo alone.

        False if the loudest mic sample is above double_talk_ratio times the loudest reference
        sample in `reference` (the block and its history), or if the reference is silent (all below 1e-4).
        With double_talk_ratio None, only the silence rule applies.
        """
        raise NotImplementedError("HINT: compare the two peaks, in absolute value.")

    def process(self, reference: np.ndarray, mic: np.ndarray) -> np.ndarray:
        """Return the mic with the echo removed. Both inputs have the same length, a multiple of block.

        State (weights and history) carries over between calls: splitting a signal into
        frames must not change the result.
        """
        raise NotImplementedError("HINT: handle one block at a time: build X from history and new samples, compute e, learn if allowed, move the history on.")
