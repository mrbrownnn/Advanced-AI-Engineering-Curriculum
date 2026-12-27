"""Full, spatial and temporal attention over a grid of T x S tokens (Lesson GM7.2).

q, k and v have shape (..., T, S, d). The result has the same shape as v. There is one
head and there are no weights, so the shapes and the axes are the whole exercise. Call
torch.nn.functional.scaled_dot_product_attention, which attends over dimension -2.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def full_attention(q, k, v):
    """Every token attends to all T * S tokens."""
    q, k, flat = (x.flatten(-3, -2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, flat).reshape(v.shape)


def spatial_attention(q, k, v):
    """Every token attends to the S tokens of its own latent frame."""
    return F.scaled_dot_product_attention(q, k, v)


def temporal_attention(q, k, v):
    """Every token attends to the T tokens at its own spatial position."""
    q, k, v = (x.transpose(-3, -2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(-3, -2).contiguous()


def impulse_reach(layer, t: int, s: int, source: tuple[int, int], d: int = 8):
    """Bool tensor (T, S): which output tokens change when only token `source` is non-zero.

    `layer` takes one tensor x of shape (T, S, d) and returns the same shape.
    An all-zero input must map to zero for this to be an impulse test.
    """
    x = torch.zeros(t, s, d)
    x[source] = 1.0
    return layer(x).abs().amax(-1) > 1e-9


def time_call(fn, clock, repeats: int = 5) -> float:
    """Median seconds of fn() over `repeats` calls, after one call that is not counted.

    `clock` returns seconds. Read it once before and once after each counted call.
    """
    fn()
    samples = []
    for _ in range(repeats):
        start = clock()
        fn()
        samples.append(clock() - start)
    return float(torch.tensor(samples, dtype=torch.float64).quantile(0.5))


def loglog_slope(xs, ys) -> float:
    """Least-squares slope of log(y) against log(x): the measured exponent."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
