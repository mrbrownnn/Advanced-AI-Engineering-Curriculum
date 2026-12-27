"""Coverage, fidelity, and the metrics that mix them (Lesson GM1.3). Reference."""
from __future__ import annotations

import math

import numpy as np
import torch


def jsd(p, q):
    def kl(a, b):
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def best_discriminator_value(p, q):
    return -math.log(4) + 2 * jsd(p, q)


def mode_shares(samples, centers, std):
    distance, nearest = torch.cdist(samples, centers).min(1)
    return torch.bincount(nearest[distance <= 3 * std], minlength=len(centers)) / len(samples)


def covered_modes(shares, min_share=0.05):
    return int((shares >= min_share).sum())


def off_manifold_share(shares):
    return 1.0 - float(shares.sum())


def frechet_distance(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # The eigenvalues of S1 S2 are real and >= 0, so the trace of its root is a sum of square roots.
    root = np.sqrt(np.clip(np.linalg.eigvals(s1 @ s2).real, 0, None)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * root)


def precision_recall(real, fake, k=3):
    def inside(points, support):
        radius = torch.cdist(support, support).kthvalue(k + 1, dim=1).values    # rank 1 is the point itself
        return float((torch.cdist(points, support) <= radius).any(1).float().mean())
    return inside(fake, real), inside(real, fake)
