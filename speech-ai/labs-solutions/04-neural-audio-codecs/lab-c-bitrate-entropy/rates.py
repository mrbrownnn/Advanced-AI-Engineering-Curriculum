"""Three rates that share the name "bitrate", and the level counts behind them. NumPy only."""
from __future__ import annotations

import math

import numpy as np


def plugin_entropy(idx):
    p = np.unique(idx, return_counts=True)[1] / len(idx)
    return float(-(p * np.log2(p)).sum())


def uniform_reference(n, size, rng, repeats=20):
    return float(np.mean([plugin_entropy(rng.integers(0, size, n)) for _ in range(repeats)]))


def adaptive_code_bits(idx, size, prior=0.5):
    counts, bits = [prior] * size, 0.0
    for seen, k in enumerate(np.asarray(idx).tolist()):
        bits -= math.log2(counts[k] / (seen + size * prior))
        counts[k] += 1
    return bits


def rate_report(codes, size, frame_rate):
    frames, levels = codes.shape
    return {"nominal_bps": frame_rate * levels * math.log2(size),
            "entropy_bps": frame_rate * sum(plugin_entropy(codes[:, q]) for q in range(levels)),
            "adaptive_bps": frame_rate * sum(adaptive_code_bits(codes[:, q], size) for q in range(levels)) / frames,
            "tokens_per_s": float(frame_rate * levels)}


def saturation_level(distance, tolerance):
    outside = np.flatnonzero(np.abs(np.asarray(distance) - distance[-1]) > tolerance)
    return int(outside[-1]) + 2 if len(outside) else 1


def levels_for_batch(batch, total, p, rng):
    out = np.full(batch, total)
    n = int(batch * p)
    out[:n] = rng.integers(1, total + 1, n)
    return out
