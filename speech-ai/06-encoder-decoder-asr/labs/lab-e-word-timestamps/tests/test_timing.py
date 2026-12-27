"""Word starts, tolerance curves, slices and head choice."""
import numpy as np
import pytest

from timing import after_pause, best_heads, head_scores, tolerance_curve, word_starts
from toy_attention import TRACKING, attention, make_clip


def test_word_starts_use_the_first_token():
    assert np.array_equal(word_starts(np.array([0.1, 0.2, 0.5, 0.9, 1.0]), [0, 0, 1, 2, 2]), [0.1, 0.5, 0.9])


def test_tolerance_curve():
    e = np.array([0.02, -0.02, 0.05, -0.3, 0.1 + 0.1])
    assert tolerance_curve(e) == {0.02: (2, 5), 0.05: (3, 5), 0.10: (3, 5), 0.20: (4, 5)}, \
        "HINT: early errors count too, and an error equal to the tolerance is inside."


def test_after_pause():
    s, e = np.array([0.6, 1.0, 2.0, 2.4]), np.array([1.0, 1.5, 2.3, 2.9])
    assert after_pause(s, e).tolist() == [True, False, True, False], \
        "HINT: silence before the word. For the first word it starts at 0."


def test_head_scores_measure_weight_near_the_token():
    w = np.zeros((2, 100))
    w[0, 10:20] = 1
    w[1, 60:70], w[1, 0:10] = 1, 3
    s = head_scores({(0, 0): w}, [(0.2, 0.4), (1.2, 1.4)])
    assert s[0, 0] == pytest.approx((1 + 0.25) / 2), "HINT: a share per token first, then the mean over tokens."


def test_best_heads_ranks_the_mean():
    a, b = {(0, 0): 0.9, (0, 1): 0.5, (1, 0): 0.6}, {(0, 0): 0.1, (0, 1): 0.7, (1, 0): 0.6}
    assert best_heads([a, b], 2) == [(0, 1), (1, 0)], "HINT: both have mean 0.6; the smaller pair comes first."


def test_calibration_finds_the_tracking_heads():
    clips = [make_clip(40 + i, words=8) for i in range(2)]
    scores = [head_scores(attention(c, "tuned", seed=i), c.row_spans) for i, c in enumerate(clips)]
    assert set(best_heads(scores, 4)) == set(TRACKING["tuned"]), "HINT: check the near-the-token test."
