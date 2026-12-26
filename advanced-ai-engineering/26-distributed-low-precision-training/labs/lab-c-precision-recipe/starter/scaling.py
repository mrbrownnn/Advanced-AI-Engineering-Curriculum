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
    raise NotImplementedError("HINT: s_q = x_max / q_max in Lesson 26.5.")


def fake_quant(x, scale, fmt: Format, rng=None) -> np.ndarray:
    """Quantize with a scale (a number, or an array that broadcasts) and reconstruct."""
    raise NotImplementedError("HINT: divide, round, multiply back.")


class DelayedScale:
    """One scale per tensor, from the amax of EARLIER steps only."""

    def __init__(self, fmt: Format, history: int):
        self.fmt = fmt
        self.amax = deque(maxlen=history)

    def step(self, x) -> tuple[np.ndarray, float]:
        """(reconstruction, scale used). The scale is based on the largest amax of the last
        `history` calls, not counting this one. The first call has no history and uses its own amax.
        """
        raise NotImplementedError("HINT: two things happen in each step. Their order is what makes the scale delayed.")


def block_amax(x: np.ndarray, block: int, axis: int) -> np.ndarray:
    """Largest |x| of each run of `block` neighbours along `axis`, repeated to the shape of x.

    The length of that axis is a multiple of block.
    """
    raise NotImplementedError("HINT: move the axis to the end, and reshape so that one block becomes one row.")


def quant_mx(x: np.ndarray, fmt: Format, block: int = 32, axis: int = -1, rng=None) -> np.ndarray:
    """MX-like: each block has its own POWER-OF-TWO scale, rounded up so that nothing saturates."""
    raise NotImplementedError("HINT: take the ideal scale of each block, then the next power of two that is not smaller.")


def quant_two_level(x: np.ndarray, fmt: Format, block: int = 16, axis: int = -1, rng=None) -> np.ndarray:
    """NVFP4-inspired toy: a scale per block, and those scales are themselves stored in E4M3.

    One float64 tensor scale maps the largest block scale to the largest E4M3 value. A block
    scale that rounds to zero is replaced by the smallest positive E4M3 value, 2^-9.
    """
    raise NotImplementedError("HINT: the block scales are a tensor too. Quantize them exactly as you would quantize any tensor.")


def hadamard(n: int) -> np.ndarray:
    """The n x n Hadamard matrix divided by sqrt(n), n a power of two. H = H.T and H @ H = I."""
    raise NotImplementedError("HINT: H of size 2k is [[H, H], [H, -H]].")


def saturation_rate(x, scale, fmt: Format) -> float:
    """Share of elements whose size is above the largest value the scaled format can hold."""
    raise NotImplementedError("HINT: compare |x| with the largest reconstruction.")


def zeroed_rate(x, xhat) -> float:
    """Share of the NONZERO elements that became exactly zero."""
    raise NotImplementedError("HINT: what is the denominator?")
