"""FID, its noise floor, and the comparison rules (Lesson GM6.3). You write this file.

Features are arrays [N, D], one row per image. Compute in float64.
"""
from __future__ import annotations


def gaussian_stats(x):
    """(mean [D], covariance [D, D]) of the rows, with the unbiased N - 1 divisor. D may be 1."""
    raise NotImplementedError("HINT: check the shape of the covariance when D = 1.")


def frechet(mu_a, cov_a, mu_b, cov_b) -> float:
    """Squared Frechet distance between two Gaussians, the FID formula of Lesson GM6.3.

    The covariances need not commute. The product of two covariances is not symmetric in
    general, but its eigenvalues are real and not negative, up to rounding.
    """
    raise NotImplementedError("HINT: the trace of a matrix root needs only eigenvalues. See the source trace in §05.")


def fid(a, b) -> float:
    """FID between two feature sets."""
    raise NotImplementedError("HINT: compose the two functions above.")


def real_floor(real, n: int, reps: int, seed: int = 0):
    """Array [reps]: FID between two random DISJOINT subsets of `real`, n images each.

    Seeded, with a new random split each time. ValueError if real has fewer than 2n rows.
    """
    raise NotImplementedError("HINT: a shared image makes two subsets look more alike than two samples are.")


def within_floor(fid_a: float, fid_b: float, floor) -> bool:
    """True if the two models differ by no more than the real-vs-real SPREAD.

    Spread = 97.5% quantile minus 2.5% quantile of `floor` (numpy's default method).
    fid_a, fid_b, and floor must come from the same n.
    """
    raise NotImplementedError("HINT: the level of the floor is a bias that both models share. The spread is noise.")


def wins_needed(pairs: int, alpha: float = 0.05) -> int | None:
    """Blinded comparison without ties: the fewest wins that a two-sided exact sign test
    calls significant (p <= alpha) if there is truly no preference. None if even all
    `pairs` wins would not be enough."""
    raise NotImplementedError("HINT: with no preference, wins are coin flips. Count both tails.")
