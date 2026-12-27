"""Pooling, the margin loss, and scores (Lesson 7.3). You write this file.

stats_pool and aam_logits take torch tensors and must stay differentiable.
"""
from __future__ import annotations


def stats_pool(x):
    """[batch, time, channels] -> [batch, 2 * channels]: means first, then standard deviations.

    Use the population standard deviation (divide by time) and add 1e-6 to the variance
    before the root, so that one constant channel does not give an infinite gradient.
    """
    raise NotImplementedError("HINT: time is the axis that must disappear.")


def aam_logits(cos, y, margin: float = 0.2, scale: float = 30.0):
    """Logits for cross entropy. cos is [batch, classes], y the integer target class per row.

    Target entry: scale * cos(theta + margin). Other entries: scale * cos(theta). Clamp the
    cosine to [-1 + 1e-6, 1 - 1e-6] before arccos. Ignore the case theta + margin > pi.
    """
    raise NotImplementedError("HINT: change one entry per row and leave the others alone.")


def cos_to_distance(cos):
    """Euclidean distance between two unit vectors with this cosine."""
    raise NotImplementedError("HINT: expand the squared norm of u - v.")


def distance_to_cos(d):
    """Inverse of cos_to_distance."""
    raise NotImplementedError("HINT: Lesson 7.4 states it.")


def eer(same, different) -> float:
    """Equal error rate of a cosine threshold.

    Accept a pair when score >= t. Try every observed score as t. Take the t where
    |false accept rate - false reject rate| is smallest (the lowest such t on a tie) and
    return the mean of the two rates there.
    """
    raise NotImplementedError("HINT: false accepts come from `different`, false rejects from `same`.")
