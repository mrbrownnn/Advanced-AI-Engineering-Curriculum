"""Fuse y = silu(x + b), b a scalar, silu(t) = t / (1 + exp(-t)). You write this file.

A kernel handles BLOCK logical elements starting at ctx.pid * BLOCK. Buffers may be
strided: logical element i lives in physical slot i * buf.stride. n is the number of
logical elements and need not be a multiple of BLOCK.
"""
from __future__ import annotations

import numpy as np

from machine import Buffer, Context, Machine


def silu(t: np.ndarray) -> np.ndarray:
    """Provided. Finite for every finite float32 input."""
    return t * (0.5 * (1.0 + np.tanh(0.5 * t))).astype(t.dtype)


def grid_size(n: int, block: int) -> int:
    """Program instances needed to cover n elements."""
    raise NotImplementedError("HINT: what happens to the elements after the last full block?")


def bias_add_kernel(ctx: Context, x: Buffer, out: Buffer, b: float, n: int, *, BLOCK: int) -> None:
    """out = x + b for this instance's block."""
    raise NotImplementedError("HINT: offsets, mask, load, transform, store; Lesson 5.2 draws the order.")


def silu_kernel(ctx: Context, x: Buffer, out: Buffer, n: int, *, BLOCK: int) -> None:
    """out = silu(x) for this instance's block."""
    raise NotImplementedError("HINT: same skeleton as bias_add_kernel.")


def fused_kernel(ctx: Context, x: Buffer, out: Buffer, b: float, n: int, *, BLOCK: int) -> None:
    """out = silu(x + b) for this instance's block. The sum never leaves the instance."""
    raise NotImplementedError("HINT: which load and which store disappear?")


def run_unfused(machine: Machine, x: Buffer, out: Buffer, b: float, block: int) -> None:
    """Two launches with a contiguous temporary of x.n elements between them."""
    raise NotImplementedError("HINT: the temporary is a Buffer too, and its traffic counts.")


def run_fused(machine: Machine, x: Buffer, out: Buffer, b: float, block: int) -> None:
    """One launch, no temporary."""
    raise NotImplementedError("HINT: pass kernel arguments through machine.launch(args=...).")
