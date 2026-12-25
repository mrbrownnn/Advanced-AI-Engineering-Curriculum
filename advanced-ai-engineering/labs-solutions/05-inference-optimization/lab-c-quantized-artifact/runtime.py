"""Provided. A small NumPy runtime that executes an Artifact. Not part of the exercise.

It has one tiled kernel per supported (bits, group) pair. Every other artifact still
runs, through a fallback that rebuilds the whole float32 matrix on each call. Both
give the same numbers; they differ in memory and in the operators that run. NumPy has
no fast integer matmul, so both paths end in a float32 matmul.
"""
from __future__ import annotations

import numpy as np

from quantize import dequantize, expand, unpack_int4

TILED = {(4, 32), (4, 128), (8, 128)}
TILE_ROWS = 64


def is_supported(art) -> bool:
    return (art.bits, art.group) in TILED


def _rows(art, rows, log, tag):
    codes, scales = art.codes[rows], art.scales[rows]
    if art.bits == 4:
        log.append(f"unpack_int4{tag}")
        codes = unpack_int4(codes, art.shape[1])
    log.append(f"dequantize{tag}")
    return dequantize(codes, expand(scales, art.group, art.shape[1]).astype(np.float32), 0)


def linear(art, x: np.ndarray, log: list | None = None) -> np.ndarray:
    """x [n, inputs] -> [n, outputs]. Appends the operators that ran to log."""
    log = [] if log is None else log
    if not is_supported(art):
        w = _rows(art, slice(None), log, "_full")
        log.append("matmul_f32")
        return x @ w.T
    out = np.empty((len(x), art.shape[0]), dtype=np.float32)
    for r in range(0, art.shape[0], TILE_ROWS):
        rows = slice(r, r + TILE_ROWS)
        out[:, rows] = x @ _rows(art, rows, log, "_tile").T
        log.append("matmul_f32_tile")
    return out
