"""Boundaries, curves and drift, on hand-made inputs with known answers."""
import math

import numpy as np
import pytest

from measure import (call_levels, calls, column_diff, decode_boundaries, drift_terms, extension_boundaries,
                     frame_diff, growth_ratio, predicted_drift, spike_ratio, tile_boundaries)

HCALL = "HINT: the first call gives fc frames. How many new frames does each later call add?"
HDEC = "HINT: how many pixel frames does the first latent frame decode to? And each later one?"
MASK = np.zeros((4, 6), bool)
MASK[:2] = True


def test_calls_worked_example():
    assert calls(480, 49, 9) == 12 and calls(480, 49, 18) == 15, HCALL
    assert calls(1, 49, 9) == 1 and calls(49, 49, 9) == 1 and calls(50, 49, 9) == 2, \
        "HINT: a request shorter than one call still needs one call."


def test_extension_boundaries():
    got = extension_boundaries(480, 49, 9)
    assert got[:3] == [49, 89, 129] and len(got) == 11 and got[-1] < 480, f"{got}. {HCALL}"
    assert extension_boundaries(49, 49, 9) == []


def test_decode_boundaries():
    assert decode_boundaries(49, 3, 4) == [9, 21, 33, 45], f"{decode_boundaries(49, 3, 4)}. {HDEC}"
    assert decode_boundaries(17, 1, 4) == [1, 5, 9, 13], HDEC
    assert decode_boundaries(49, 13, 4) == [] and decode_boundaries(49, None, 4) == [], \
        "HINT: one chunk has no boundary."
    assert decode_boundaries(25, 6, 4) == [21], HDEC


def test_tile_boundaries():
    assert tile_boundaries(32, 8, 2) == [16] and tile_boundaries(32, 5, 2) == [10, 20, 30]
    assert tile_boundaries(32, None, 2) == [] and tile_boundaries(32, 16, 2) == [], "HINT: tile counts latent columns."


def test_frame_diff_sees_only_static_pixels():
    video = np.zeros((4, 4, 6))
    video[2:] += 0.5
    video[3, :2, ::2] -= 0.2
    video[:, 2:] = np.random.default_rng(0).random((4, 2, 6))
    assert frame_diff(video, MASK) == pytest.approx([0, 0, 0.5, 0.1]), \
        "HINT: absolute value per pixel, then the mean, and only where the mask is True."


def test_column_diff_uses_the_error_not_the_texture():
    texture = np.random.default_rng(1).random((3, 4, 6))
    video = texture.copy()
    video[:, :, 3:] += 0.25
    video[:, 2:] += np.random.default_rng(2).random((3, 2, 6))
    assert column_diff(video, texture, MASK) == pytest.approx([0, 0, 0, 0.25, 0, 0]), \
        "HINT: subtract the reference first. The picture itself has edges, and the lane is not static."


def test_spike_ratio():
    curve = np.array([0, 1, 1, 8, 1, 50, 4, 1.0])
    assert spike_ratio(curve, [3, 6]) == pytest.approx(6), \
        "HINT: one large value that is not on a boundary must not hide or create the ratio."
    assert spike_ratio(np.array([0, 0, 0.01, 0, 0]), [2]) == pytest.approx(100), "HINT: use the floor."
    assert math.isnan(spike_ratio(curve, [])), "HINT: no boundary, no ratio."


def test_call_levels_split_at_the_boundaries():
    background = np.random.default_rng(3).random((4, 6))
    video = background + np.repeat([0.1, 0.3, 0.2], [5, 3, 3])[:, None, None]
    video[:, 2:] = 0
    assert call_levels(video, background, MASK, [5, 8]) == pytest.approx([0.1, 0.3, 0.2]), \
        "HINT: a boundary is the first frame of the new call."


def test_drift_worked_example():
    assert predicted_drift(12, 1, 2) == pytest.approx((11, 6.633), abs=1e-3), \
        "HINT: 12 calls have 11 boundaries. Which part adds up, and which adds in variance?"


def test_drift_terms_recover_known_values():
    steps = np.random.default_rng(4).normal(0.5, 0.2, (400, 11))
    levels = np.concatenate([np.full((400, 1), 3.0), 3 + steps.cumsum(1)], 1)
    b, sigma = drift_terms(levels)
    assert b == pytest.approx(0.5, abs=0.02), "HINT: the first level is not zero. Bias is change per boundary."
    assert sigma == pytest.approx(0.2, abs=0.02), "HINT: spread of the steps, not of the levels, and not around zero."


def test_growth_ratio():
    n = np.arange(9)
    assert growth_ratio(5 + 0.1 * n) == pytest.approx(2), "HINT: measure drift from the first call."
    assert growth_ratio(1 - 0.5 ** n) == pytest.approx(1.0625, abs=1e-3)
