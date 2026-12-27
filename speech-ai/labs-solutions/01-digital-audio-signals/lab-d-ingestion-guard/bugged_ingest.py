"""The new Python ingestion service: int16 file samples in, 16 kHz mono float out.

A file can be hours long, so the service holds one block at a time. Peak memory does
not depend on the length of the file. Blocks hold a whole number of rate-conversion periods, so
the output length and timing are exact.
"""
from __future__ import annotations

import math

import numpy as np

from corpus import FS, convert


class IngestService:
    def __init__(self, block_seconds: float = 1.0):
        self.block_seconds = block_seconds
        self.files = self.samples_out = 0

    def _mono(self, raw: np.ndarray) -> np.ndarray:
        x = raw.astype(np.float64) / 32768
        return x if x.ndim == 1 else x.mean(axis=1)

    def ingest(self, raw: np.ndarray, rate: int) -> np.ndarray:
        """raw is int16, [samples] or [samples, channels], at `rate` Hz."""
        period = rate // math.gcd(rate, FS)
        block = max(1, int(self.block_seconds * rate) // period) * period
        side = math.ceil(40 * max(rate, FS) / FS / period) * period     # more than half the filter length
        out = []
        for start in range(0, len(raw), block):
            left = min(side, start)
            y = convert(self._mono(raw[start - left:start + block + side]), rate, FS)
            skip = left // period * (FS // math.gcd(rate, FS))
            size = -(-min(block, len(raw) - start) * FS // rate)
            out.append(y[skip:skip + size])
        self.files += 1
        self.samples_out += sum(len(y) for y in out)
        return np.concatenate(out) if out else np.zeros(0)
