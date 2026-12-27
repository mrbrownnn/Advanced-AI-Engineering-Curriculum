"""Weights, intervals, and pairing."""
import numpy as np
import pytest

from bootstrap import difference_interval, percentile_interval, replicates_of, weights, wer_interval
from population import Population, sample


def test_utterance_weights():
    w = weights(np.arange(50), 400, seed=1)
    assert w.shape == (400, 50)
    assert (w.sum(1) == 50).all(), "HINT: a resample has as many units as the data."
    assert w.max() >= 3 and (w == 0).any(), "HINT: with replacement, some utterances repeat and some are absent."
    assert abs(np.mean(w == 0) - 0.364) < 0.02, "HINT: about (1 - 1/50)^50 of the utterances are absent."


def test_speaker_weights_move_together():
    speaker = np.array([7, 3, 7, 3, 3, 9, 1])
    w = weights(speaker, 500, seed=2)
    for s in (3, 7):
        assert (w[:, speaker == s] == w[:, speaker == s][:, :1]).all(), \
            "HINT: all utterances of one speaker enter together, the same number of times."
    first = w[:, [6, 1, 0, 5]]                      # one column per speaker
    assert (first.sum(1) == 4).all(), "HINT: draw as many speakers as there are speakers, not utterances."
    assert (w > 1).any(), "HINT: a speaker who is drawn twice counts twice."


def test_weights_are_seeded():
    g = np.arange(30)
    assert (weights(g, 20, 5) == weights(g, 20, 5)).all() and (weights(g, 20, 5) != weights(g, 20, 6)).any()


def test_replicates_are_weighted_pooled_rates():
    w = np.array([[1, 1, 1], [2, 0, 1], [0, 3, 0]])
    got = replicates_of([1, 0, 4], [10, 2, 8], w)
    assert got == pytest.approx([5 / 20, 6 / 28, 0.0]), "HINT: a resample has its own number of reference words."


def test_percentile_convention():
    v = np.random.default_rng(0).permutation(np.arange(1, 1001))
    assert percentile_interval(v) == (25, 975), "HINT: sort first; ranks count from 1."
    assert percentile_interval(v, 0.9) == (50, 950), "HINT: the level is an argument."


def test_lesson_example_3():
    e, n = np.array([1] * 8 + [0] * 92), np.full(100, 10)
    point, lo, hi = wer_interval(e, n, weights(np.arange(100), 1000, 0))
    assert point == pytest.approx(0.008)
    assert 0.002 <= lo <= 0.004 and 0.012 <= hi <= 0.015, f"[{lo}, {hi}] HINT: the lesson has [0.003, 0.014]."


def test_shared_weights_cancel_shared_difficulty():
    d = sample(Population(speaker_sd=0.8), 40, 8, seed=3)
    w = weights(d.speaker, 1000, 0)
    same = difference_interval(d.errors_a, d.errors_a + 1, np.full(len(d.words), 10), w, w)
    assert same == pytest.approx((0.1, 0.1, 0.1)), "HINT: B makes one more error everywhere. Subtract per replicate."
    paired = difference_interval(d.errors_a, d.errors_b, d.words, w, w)
    loose = difference_interval(d.errors_a, d.errors_b, d.words, w, weights(d.speaker, 1000, 1))
    assert paired[0] == loose[0] == pytest.approx((d.errors_b.sum() - d.errors_a.sum()) / d.words.sum()), \
        "HINT: the sign is B minus A."
    assert loose[2] - loose[1] > 1.5 * (paired[2] - paired[1]), "HINT: which weights did each system get?"
