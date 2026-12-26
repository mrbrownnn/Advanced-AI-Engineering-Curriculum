"""Scale policies: when a scale is computed, and how many values share it (Lesson 26.5).

A scale s maps x to x / s before rounding, and the reconstruction is s * quantize(x / s).
You write the TODOs.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from formats import E4M3, Format, quantize


def scale_for(amax: float, fmt: Format) -> float:
    """The scale that maps amax to the largest value of fmt. 1.0 when amax is 0."""
    return amax / fmt.max if amax > 0 else 1.0


def fake_quant(x, scale, fmt: Format, rng=None) -> np.ndarray:
    """Quantize with a scale (a number, or an array that broadcasts) and reconstruct."""
    return scale * quantize(np.asarray(x) / scale, fmt, rng)


class DelayedScale:
    """One scale per tensor, from the amax of EARLIER steps only."""

    def __init__(self, fmt: Format, history: int):
        self.fmt = fmt
        self.amax = deque(maxlen=history)

    def step(self, x) -> tuple[np.ndarray, float]:
        """(reconstruction, scale used). The scale is based on the largest amax of the last
        `history` calls, not counting this one. The first call has no history and uses its own amax.
        """
        now = float(np.abs(x).max())
        scale = scale_for(max(self.amax) if self.amax else now, self.fmt)
        self.amax.append(now)
        return fake_quant(x, scale, self.fmt), scale


def block_amax(x: np.ndarray, block: int, axis: int) -> np.ndarray:
    """Largest |x| of each run of `block` neighbours along `axis`, repeated to the shape of x.

    The length of that axis is a multiple of block.
    """
    y = np.moveaxis(np.abs(x), axis, -1)
    top = y.reshape(*y.shape[:-1], -1, block).max(-1)
    return np.moveaxis(np.repeat(top, block, axis=-1), -1, axis)


def quant_mx(x: np.ndarray, fmt: Format, block: int = 32, axis: int = -1, rng=None) -> np.ndarray:
    """MX-like: each block has its own POWER-OF-TWO scale, rounded up so that nothing saturates."""
    top = block_amax(x, block, axis)
    scale = np.exp2(np.ceil(np.log2(np.where(top > 0, top, fmt.max) / fmt.max)))
    return fake_quant(x, scale, fmt, rng)


def quant_two_level(x: np.ndarray, fmt: Format, block: int = 16, axis: int = -1, rng=None) -> np.ndarray:
    """NVFP4-inspired toy: a scale per block, and those scales are themselves stored in E4M3.

    One float64 tensor scale maps the largest block scale to the largest E4M3 value. A block
    scale that rounds to zero is replaced by the smallest positive E4M3 value, 2^-9.
    """
    ideal = block_amax(x, block, axis) / fmt.max
    top = scale_for(float(ideal.max()), E4M3)
    return fake_quant(x, top * np.maximum(quantize(ideal / top, E4M3), 2.0 ** -9), fmt, rng)


def hadamard(n: int) -> np.ndarray:
    """The n x n Hadamard matrix divided by sqrt(n), n a power of two. H = H.T and H @ H = I."""
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def saturation_rate(x, scale, fmt: Format) -> float:
    """Share of elements whose size is above the largest value the scaled format can hold."""
    return float(np.mean(np.abs(x) > scale * fmt.max * (1 + 1e-12)))


def zeroed_rate(x, xhat) -> float:
    """Share of the NONZERO elements that became exactly zero."""
    alive = np.asarray(x) != 0
    return float(np.mean(np.asarray(xhat)[alive] == 0)) if alive.any() else 0.0
