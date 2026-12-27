"""Full, spatial and temporal attention over a grid of T x S tokens (Lesson GM7.2).

q, k and v have shape (..., T, S, d). The result has the same shape as v. There is one
head and there are no weights, so the shapes and the axes are the whole exercise. Call
torch.nn.functional.scaled_dot_product_attention, which attends over dimension -2.
"""
from __future__ import annotations

import math  # noqa: F401

import torch  # noqa: F401
import torch.nn.functional as F  # noqa: F401


def full_attention(q, k, v):
    """Every token attends to all T * S tokens."""
    raise NotImplementedError("HINT: merge T and S into one sequence, attend, then restore the shape.")


def spatial_attention(q, k, v):
    """Every token attends to the S tokens of its own latent frame."""
    raise NotImplementedError("HINT: which dimension does the kernel attend over, and which ones does it treat as a batch?")


def temporal_attention(q, k, v):
    """Every token attends to the T tokens at its own spatial position."""
    raise NotImplementedError("HINT: T must become the sequence dimension. A reshape does not move data between axes.")


def impulse_reach(layer, t: int, s: int, source: tuple[int, int], d: int = 8):
    """Bool tensor (T, S): which output tokens change when only token `source` is non-zero.

    `layer` takes one tensor x of shape (T, S, d) and returns the same shape.
    An all-zero input must map to zero for this to be an impulse test.
    """
    raise NotImplementedError("HINT: build the impulse, run the layer once, and look at which tokens are not zero.")


def time_call(fn, clock, repeats: int = 5) -> float:
    """Median seconds of fn() over `repeats` calls, after one call that is not counted.

    `clock` returns seconds. Read it once before and once after each counted call.
    """
    raise NotImplementedError("HINT: warm up once, then summarise so that one slow call does not matter.")


def loglog_slope(xs, ys) -> float:
    """Least-squares slope of log(y) against log(x): the measured exponent."""
    raise NotImplementedError("HINT: fit a straight line to the logarithms.")
