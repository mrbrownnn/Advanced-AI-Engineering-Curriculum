"""Clustering turns, and the error it causes (Lesson 7.4). You write this file."""
from __future__ import annotations


def ahc(x, threshold: float | None = None, n_clusters: int | None = None):
    """Agglomerative clustering with centroid linkage. Return integer labels [n].

    x is [n, d], usually unit rows. Start with one cluster per row. Repeat: find the two
    clusters whose centroids are closest in Euclidean distance and merge them. The centroid
    is the plain mean of all member rows. Do NOT normalize it again.
    Exactly one stop rule is given (else ValueError):
      threshold   stop before the first merge whose distance is greater than threshold
      n_clusters  stop when this many clusters remain (or n, if there are fewer rows)
    Labels are 0, 1, ... in order of first appearance. Write the loop yourself: no scipy
    linkage. n is below 100, so O(n^3) is fine.
    """
    raise NotImplementedError("HINT: keep a list of member index lists.")


def identity_errors(ref, hyp, seconds):
    """Which turns carry the wrong name after the best one-to-one label mapping?

    ref, hyp are integer labels per turn, seconds the turn lengths. Map hypothesis labels to
    reference labels one to one so that correctly named time is largest. Return a boolean
    array: True where the turn is wrong. A turn in an unmapped cluster is wrong.
    """
    raise NotImplementedError("HINT: a table of shared time, then scipy.optimize.linear_sum_assignment.")


def confusion(ref, hyp, seconds) -> float:
    """Wrong time / total time, from identity_errors."""
    raise NotImplementedError("HINT: weight by time, not by number of turns.")


def error_shares(wrong, seconds, groups: dict) -> dict:
    """For each named boolean group of turns: (share of wrong time, share of all time).

    A share of wrong time says nothing alone: compare it with the group's share of all time.
    If no time is wrong, the first number is 0.0.
    """
    raise NotImplementedError("HINT: same numerator filter, two different denominators.")
