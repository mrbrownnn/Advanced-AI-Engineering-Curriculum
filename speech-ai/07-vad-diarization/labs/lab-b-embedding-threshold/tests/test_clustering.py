"""Centroid-linkage AHC and identity errors."""
import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage

from clustering import ahc, confusion, error_shares, identity_errors

HC = "HINT: recompute the centroid from all members, and leave its length alone."


def unit(degrees):
    a = np.radians(degrees)
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def test_worked_example():
    x = unit([0, 20, 90, 100])
    assert list(ahc(x, threshold=0.6)) == [0, 0, 1, 1], HC
    assert list(ahc(x, threshold=0.34)) == [0, 1, 2, 2], "HINT: 20 degrees is a distance of 0.347."


def test_centroids_keep_their_shrunken_length():
    x = unit([0, 40, 100, 140])                         # pairs 0.684; centroids 2 cos20 sin50 = 1.4397
    assert list(ahc(x, threshold=1.45)) == [0, 0, 0, 0], HC      # unit centroids would be 1.532 apart
    assert list(ahc(x, threshold=1.43)) == [0, 0, 1, 1], HC


def test_same_partition_as_scipy():
    rng = np.random.default_rng(0)
    for trial in range(12):
        x = rng.normal(size=(30, 5)) + 2.5 * rng.normal(size=(4, 5))[rng.integers(0, 4, 30)]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        t = rng.uniform(0.3, 1.1)
        want = fcluster(linkage(x, "centroid"), t, criterion="distance")
        got = ahc(x, threshold=t)
        assert ((want[:, None] == want) == (got[:, None] == got)).all(), f"threshold {t:.2f}. {HC}"
        first = [int(np.flatnonzero(got == k)[0]) for k in range(got.max() + 1)]
        assert first == sorted(first), "HINT: number the clusters by first appearance."


def test_count_rule_and_arguments():
    x = unit([0, 5, 50, 90, 100])
    for n in (1, 2, 3, 5, 9):
        assert len(set(ahc(x, n_clusters=n))) == min(n, 5), "HINT: the count overrides distance."
    for bad in ({}, {"threshold": 0.5, "n_clusters": 2}):
        with pytest.raises(ValueError):
            ahc(x, **bad)


def test_identity_errors_use_time_and_one_to_one_names():
    ref, hyp, sec = [0, 0, 1, 1], [1, 1, 0, 1], [3, 2, 4, 1]
    assert list(identity_errors(ref, hyp, sec)) == [False, False, False, True], "HINT: cluster numbers are arbitrary names."
    assert confusion(ref, hyp, sec) == pytest.approx(0.1), "HINT: seconds, not turns."
    assert confusion([0, 0, 0, 1], [0, 1, 2, 3], [5, 3, 1, 2]) == pytest.approx(4 / 11), \
        "HINT: a split speaker keeps only one of its clusters."
    assert confusion([0, 1, 2], [0, 0, 0], [5, 3, 1]) == pytest.approx(4 / 9), "HINT: a merged cluster gets one name."
    assert confusion([0, 1, 1], [0, 0, 0], [10, 1, 1]) == pytest.approx(2 / 12), \
        "HINT: the name goes to the speaker with more time, not with more turns."


def test_mapping_is_optimal_not_greedy():
    # Shared time: cluster 0 -> (10, 9), cluster 1 -> (9, 0). Taking the 10 first gives 10, not 18.
    assert confusion([0, 1, 0], [0, 0, 1], [10, 9, 9]) == pytest.approx(10 / 28), \
        "HINT: the largest single cell need not be part of the best mapping."


def test_error_shares():
    wrong, sec = np.array([True, False, True, False]), [1, 5, 3, 1]
    got = error_shares(wrong, sec, {"short": np.array([True, False, False, True])})
    assert got["short"] == pytest.approx((0.25, 0.2)), "HINT: wrong time over wrong time, all time over all time."
    assert error_shares(np.zeros(4, bool), sec, {"g": wrong})["g"] == pytest.approx((0.0, 0.4))
