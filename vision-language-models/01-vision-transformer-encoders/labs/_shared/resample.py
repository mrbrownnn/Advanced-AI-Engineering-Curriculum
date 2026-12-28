"""Bicubic resizing of 8-bit images, three ways. Provided; not part of any exercise.

"pil8"   two passes (columns, then rows) in 22-bit fixed point, rounded to 8 bits after EACH pass.
         This is the published method of Pillow's resampler, written here in NumPy. It is not Pillow.
"torch"  PyTorch's bicubic kernel with antialias=True in float32, rounded once at the end.
"noaa"   the same PyTorch call with antialias=False.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse

PRECISION = 22


def _cubic(x, a=-0.5):
    x = np.abs(x)
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * a
    return np.where(x < 1, near, np.where(x < 2, far, 0.0))


def _weights(n_in: int, n_out: int):
    """Sparse (n_out, n_in) fixed-point weights. The filter widens with the downsampling factor."""
    scale = n_in / n_out
    widen = max(scale, 1.0)
    rows, cols, vals = [], [], []
    for i in range(n_out):
        center = (i + 0.5) * scale
        lo = max(int(center - 2 * widen + 0.5), 0)
        hi = min(int(center + 2 * widen + 0.5), n_in)
        k = np.arange(lo, hi)
        w = _cubic((k + 0.5 - center) / widen)
        w = w / w.sum() * (1 << PRECISION)
        rows += [i] * len(k)
        cols += list(k)
        vals += list(np.where(w < 0, np.ceil(w - 0.5), np.floor(w + 0.5)))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def _pass(img, n_out):
    """Resize axis 0 of an integer image. float64 holds these integer sums exactly."""
    if img.shape[0] == n_out:
        return img
    acc = _weights(img.shape[0], n_out) @ img.reshape(img.shape[0], -1).astype(np.float64)
    out = np.floor((acc + (1 << (PRECISION - 1))) / (1 << PRECISION))
    return np.clip(out, 0, 255).astype(np.uint8).reshape(n_out, *img.shape[1:])


def resize(img: np.ndarray, height: int, width: int, backend: str = "pil8") -> np.ndarray:
    """(H, W, C) uint8 -> (height, width, C) uint8."""
    if img.shape[:2] == (height, width):
        return img.copy()
    if backend == "pil8":
        return _pass(_pass(img.transpose(1, 0, 2), width).transpose(1, 0, 2), height)
    if backend in ("torch", "noaa"):
        x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float()
        y = torch.nn.functional.interpolate(x, size=(height, width), mode="bicubic", align_corners=False,
                                            antialias=backend == "torch")
        return y[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    raise ValueError(f"unknown backend {backend!r}")
