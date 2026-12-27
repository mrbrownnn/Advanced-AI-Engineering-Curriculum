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
        loudest = float(np.max(np.abs(reference)))
        if loudest < 1e-4:
            return False
        return self.double_talk_ratio is None or float(np.max(np.abs(mic))) <= self.double_talk_ratio * loudest

    def process(self, reference: np.ndarray, mic: np.ndarray) -> np.ndarray:
        """Return the mic with the echo removed. Both inputs have the same length, a multiple of block.

        State (weights and history) carries over between calls: splitting a signal into
        frames must not change the result.
        """
        out = np.empty(len(mic))
        for at in range(0, len(mic), self.block):
            x = np.concatenate([self.history, reference[at:at + self.block]])
            rows = np.lib.stride_tricks.sliding_window_view(x, self.taps)[:, ::-1]
            d = mic[at:at + self.block]
            e = d - rows @ self.w
            out[at:at + self.block] = e
            if self.adapt(x, d):
                gram = rows @ rows.T + self.eps * np.eye(self.block)
                self.w = self.w + self.mu * rows.T @ np.linalg.solve(gram, e)
            self.history = x[self.block:]
        return out
