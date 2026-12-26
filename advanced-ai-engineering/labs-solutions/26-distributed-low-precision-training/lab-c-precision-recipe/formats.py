"""Software emulation of small number formats (Lesson 26.5). You write the TODOs.

Values stay in float64. "Quantize" means: return the nearest value that the format can hold.
This emulates the encodings only. It says nothing about any device's kernels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Format:
    """Normal values are +-(1 + f / 2^man_bits) * 2^e with e >= 1 - bias, up to `max`.

    Below 2^(1 - bias) the format has subnormals: the spacing stays the same down to zero.
    """
    name: str
    man_bits: int
    bias: int
    max: float


E4M3 = Format("E4M3", 3, 7, 448.0)
E5M2 = Format("E5M2", 2, 15, 57344.0)
E2M1 = Format("E2M1", 1, 1, 6.0)
BF16 = Format("BF16", 7, 127, (2 - 2 ** -7) * 2.0 ** 127)
INT4 = Format("INT4", 2, -1, 7.0)       # the toy signed 4-bit grid of Lesson 26.5: 0, 1, ..., 7


def quantize(x, fmt: Format, rng: np.random.Generator | None = None) -> np.ndarray:
    """Round every element to a value of fmt. Too large values saturate at +-fmt.max.

    rng None: round to nearest, and a tie goes to the even last bit. With rng: stochastic
    rounding, up with probability equal to the distance from the lower neighbour in steps.
    """
    x = np.asarray(x, dtype=float)
    size = np.abs(x)
    exponent = np.maximum(np.frexp(size)[1] - 1, 1 - fmt.bias)
    step = np.ldexp(1.0, exponent - fmt.man_bits)
    codes = size / step
    codes = np.rint(codes) if rng is None else np.floor(codes + rng.random(x.shape))
    return np.copysign(np.minimum(codes * step, fmt.max), x)


def accumulate(terms, fmt: Format | None) -> float:
    """Add the terms in order into one accumulator that is rounded to fmt after each addition.

    None means a float64 accumulator. No scale is used.
    """
    total = 0.0
    for t in terms:
        total = total + float(t)
        if fmt is not None:
            total = float(quantize(total, fmt))
    return total
