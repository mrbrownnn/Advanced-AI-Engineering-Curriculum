"""Reference: unfused and fused y = silu(x + b) on the toy machine."""
from __future__ import annotations

import numpy as np

from machine import Buffer


def silu(t):
    return t * (0.5 * (1.0 + np.tanh(0.5 * t))).astype(t.dtype)


def grid_size(n, block):
    return -(-n // block)


def _lanes(ctx, n, block):
    i = ctx.pid * block + np.arange(block)
    return i, i < n


def bias_add_kernel(ctx, x, out, b, n, *, BLOCK):
    i, mask = _lanes(ctx, n, BLOCK)
    t = ctx.load(x, i * x.stride, mask)
    ctx.store(out, i * out.stride, t + t.dtype.type(b), mask)


def silu_kernel(ctx, x, out, n, *, BLOCK):
    i, mask = _lanes(ctx, n, BLOCK)
    ctx.store(out, i * out.stride, silu(ctx.load(x, i * x.stride, mask)), mask)


def fused_kernel(ctx, x, out, b, n, *, BLOCK):
    i, mask = _lanes(ctx, n, BLOCK)
    t = ctx.load(x, i * x.stride, mask)
    ctx.store(out, i * out.stride, silu(t + t.dtype.type(b)), mask)


def run_unfused(machine, x, out, b, block):
    n, grid = x.n, grid_size(x.n, block)
    tmp = Buffer(np.empty(n, dtype=x.data.dtype))
    machine.launch(bias_add_kernel, grid, x, tmp, args=(b, n), BLOCK=block)
    machine.launch(silu_kernel, grid, tmp, out, args=(n,), BLOCK=block)


def run_fused(machine, x, out, b, block):
    machine.launch(fused_kernel, grid_size(x.n, block), x, out, args=(b, x.n), BLOCK=block)
