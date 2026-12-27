"""Coverage, fidelity, and the metrics that mix them (Lesson GM1.3). You write the TODOs.

Samples are tensors of shape (n, 2). Shares are fractions of ALL n samples.
"""
from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
import torch  # noqa: F401


def jsd(p, q):
    """Jensen-Shannon divergence in nats of two lists of probabilities. Entries may be 0."""
    raise NotImplementedError("HINT: two forward KLs to the average. A term with probability 0 contributes 0.")


def best_discriminator_value(p, q):
    """V(D*, G) for data p and generator q: the value at the optimal discriminator."""
    raise NotImplementedError("HINT: Lesson GM1.3 gives it in terms of the JSD. A perfect generator scores -ln 4.")


def mode_shares(samples, centers, std):
    """Tensor of shape (modes,): share of all samples within 3 * std of each centre.

    A sample counts for its nearest centre only. A sample far from every centre counts for none.
    """
    raise NotImplementedError("HINT: torch.cdist, then the nearest centre. The denominator includes the far samples.")


def covered_modes(shares, min_share=0.05):
    """Number of modes that hold at least min_share of the samples."""
    raise NotImplementedError("HINT: one comparison and a count.")


def off_manifold_share(shares):
    """Share of samples that are within 3 * std of no centre."""
    raise NotImplementedError("HINT: what is missing from the shares?")


def frechet_distance(a, b):
    """The FID formula on raw points: fit a Gaussian (mean, covariance) to each set.

    The covariances need not commute, so sqrt(S1) * sqrt(S2) is not the root of S1 S2.
    """
    raise NotImplementedError("HINT: you need only the TRACE of the root of S1 S2. What are the eigenvalues of a root?")


def precision_recall(real, fake, k=3):
    """(precision, recall), each in 0..1, by k-nearest-neighbour balls.

    Around every point of a set draw a ball that reaches its k-th nearest OTHER point of the
    same set. Precision: share of fake points inside at least one real ball. Recall: share of
    real points inside at least one fake ball.
    """
    raise NotImplementedError("HINT: write one helper, call it twice. Every point is its own nearest neighbour.")
