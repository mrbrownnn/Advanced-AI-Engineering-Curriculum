"""Reference: uniform quantization, INT4 packing, activation smoothing."""
from __future__ import annotations

import numpy as np


def quantize(x, scale, zero, qmin, qmax):
    return np.clip(np.rint(np.asarray(x) / scale) + zero, qmin, qmax).astype(np.int32)


def dequantize(q, scale, zero):
    return ((np.asarray(q, dtype=np.float32) - zero) * scale).astype(np.float32)


def expand(per_group, group, cols):
    return np.repeat(per_group, group, axis=1)[:, :cols]


def fit_group_scales(w, bits, group):
    top = np.maximum.reduceat(np.abs(w), np.arange(0, w.shape[1], group), axis=1)
    scale = (top / (2 ** (bits - 1) - 1)).astype(np.float16)
    scale[scale == 0] = 1
    return scale


def pack_int4(q):
    q = np.asarray(q)
    if q.min() < -8 or q.max() > 7:
        raise ValueError("code outside [-8, 7]")
    nib = (q & 0xF).astype(np.uint8)
    if nib.shape[1] % 2:
        nib = np.pad(nib, ((0, 0), (0, 1)))
    return nib[:, ::2] | (nib[:, 1::2] << 4)


def unpack_int4(packed, cols):
    nib = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.int8)
    nib[:, ::2] = packed & 0xF
    nib[:, 1::2] = packed >> 4
    nib[nib >= 8] -= 16
    return nib[:, :cols]


def smoothing_factors(act_max, weight_max, alpha=0.5):
    act_max, weight_max = np.asarray(act_max, float), np.asarray(weight_max, float)
    out = np.ones(act_max.shape)
    live = (act_max > 0) & (weight_max > 0)
    out[live] = act_max[live] ** alpha / weight_max[live] ** (1 - alpha)
    return out


def smooth(x, w, factors):
    return x / factors, w * factors
