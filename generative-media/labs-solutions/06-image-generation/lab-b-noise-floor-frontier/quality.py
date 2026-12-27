"""Reference: FID, its noise floor, and the comparison rules (Lesson GM6.3)."""
from __future__ import annotations

import math

import numpy as np


def gaussian_stats(x):
    x = np.asarray(x, dtype=np.float64)
    return x.mean(0), np.cov(x, rowvar=False).reshape(x.shape[1], x.shape[1])


def frechet(mu_a, cov_a, mu_b, cov_b) -> float:
    root = np.sqrt(np.linalg.eigvals(cov_a @ cov_b).astype(complex)).real.sum()
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a) + np.trace(cov_b) - 2 * root)


def fid(a, b) -> float:
    return frechet(*gaussian_stats(a), *gaussian_stats(b))


def real_floor(real, n: int, reps: int, seed: int = 0):
    if 2 * n > len(real):
        raise ValueError("two disjoint halves of size n need 2n images")
    rng, out = np.random.default_rng(seed), []
    for _ in range(reps):
        pick = rng.permutation(len(real))[: 2 * n]
        out.append(fid(real[pick[:n]], real[pick[n:]]))
    return np.array(out)


def within_floor(fid_a: float, fid_b: float, floor) -> bool:
    low, high = np.quantile(floor, [0.025, 0.975])
    return bool(abs(fid_a - fid_b) <= high - low)


def wins_needed(pairs: int, alpha: float = 0.05) -> int | None:
    for wins in range(pairs // 2 + 1, pairs + 1):
        if 2 * sum(math.comb(pairs, k) for k in range(wins, pairs + 1)) / 2**pairs <= alpha:
            return wins
    return None
