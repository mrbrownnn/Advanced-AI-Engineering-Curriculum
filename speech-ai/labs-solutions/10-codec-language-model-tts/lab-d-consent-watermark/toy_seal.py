"""Provided. A toy localised watermark. NOT AudioSeal: a keyed pattern and a correlator.

It keeps the interface that matters for the audit:
  embed    returns x + alpha * watermark, with a 16-bit message
  detect   returns one score in [0, 1] per 40 ms frame, and the decoded message
AudioSeal trains its generator and detector against edits. This toy does not, so its weak
edits are its own. The key plays the role of the private detector weights.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, lfilter

FRAME, BITS = 640, 16       # samples (40 ms at 16 kHz), message length


class ToySeal:
    def __init__(self, key: int):
        q, _ = np.linalg.qr(np.random.default_rng(key).standard_normal((FRAME, BITS + 1)))
        self.patterns = q.T * np.sqrt(FRAME)        # [BITS + 1, FRAME], orthogonal, RMS 1
        w = lfilter([1, -0.95], [1], self.patterns)
        self.white = w / np.linalg.norm(w, axis=1, keepdims=True)

    def watermark(self, x, message) -> np.ndarray:
        """The additive signal at alpha = 1: about 21 dB below the local level."""
        signs = 2 * np.asarray(message) - 1
        pattern = np.sqrt(0.5) * (self.patterns[0] + signs @ self.patterns[1:] / np.sqrt(BITS))
        n = len(x)
        level = np.sqrt(fftconvolve(x * x, np.ones(FRAME) / FRAME, "same").clip(0))
        return 0.09 * level * np.tile(pattern, n // FRAME + 1)[:n]

    def embed(self, x, message, alpha: float = 1.0) -> np.ndarray:
        return x + alpha * self.watermark(x, message)

    def detect(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(frame scores, message bits). The message is random when no watermark is present.

        A frame scores above 0.5 when its normalised correlation with the pattern exceeds 3
        standard deviations of white noise. The frame grid is not known after an edit, so all
        FRAME offsets are tried and the one with the highest total score is used.
        """
        y = lfilter([1, -0.95], [1], x)
        frames = (len(y) - FRAME + 1) // FRAME
        energy = np.cumsum(np.concatenate([[0], y * y]))
        norm = np.sqrt(np.maximum(energy[FRAME:] - energy[:-FRAME], 1e-12))
        z = fftconvolve(y, self.white[0][::-1], "valid") / norm * np.sqrt(FRAME)
        score = 1 / (1 + np.exp(-3 * (z[:frames * FRAME].reshape(frames, FRAME) - 3)))
        offset = int(score.sum(0).argmax())
        s = score[:, offset]
        blocks = y[offset:offset + frames * FRAME].reshape(frames, FRAME)
        soft = (s / norm[offset::FRAME][:frames]) @ (blocks @ self.white[1:].T)
        return s, (soft > 0).astype(int)
