"""Weights, ESS, and mismatch. Numbers come from Lesson 27.6."""
import numpy as np
import pytest

from correction import ess, first_minibatch_clip, mismatch, mismatch_by_bin, sequence_is, token_is

ONE = np.ones((1, 1))


def test_token_weights():
    old, roll = np.log([[0.3, 0.1, 0.5]]), np.log([[0.1, 0.2, 0.5]])
    assert np.allclose(token_is(old, roll, np.ones((1, 3))), [[3, 0.5, 1]]), "HINT: trainer over sampler."
    assert np.allclose(token_is(old, roll, [[1, 1, 0]], cap=2.0), [[2, 0.5, 0]]), "HINT: cut from above only. Padding is 0."
    assert np.isclose(token_is([[0.0]], [[-50.0]], ONE)[0, 0], np.exp(20)), "HINT: clamp the log-ratio."


def test_sequence_weights():
    old, roll = np.array([[0.1, 0.2, 9.0], [-0.1, 0.0, 0.0]]), np.zeros((2, 3))
    mask = np.array([[1, 1, 0], [1, 1, 1]])
    assert np.allclose(sequence_is(old, roll, mask), np.exp([0.3, -0.1])), "HINT: padding must not enter the product."
    assert np.allclose(sequence_is(old, roll, mask, cap=1.2), [1.2, np.exp(-0.1)]), "HINT: truncate the product, not its factors."
    assert np.isclose(sequence_is([[1.2649]], [[0.0]], ONE)[0], 3.54, atol=0.01), "HINT: Lesson 27.6 example 1."


def test_ess_worked_example():
    assert ess([1] * 7 + [10]) == pytest.approx(2.70, abs=0.005), "HINT: Lesson 27.6 example 2."
    assert ess([1] * 7 + [2]) == pytest.approx(7.36, abs=0.005), "HINT: Lesson 27.6 example 2, after truncation."
    assert ess([0.3] * 8) == pytest.approx(8) and ess([0, 0, 5]) == pytest.approx(1), "HINT: scale must not matter."


def test_mismatch_is_the_kl_from_the_sampler():
    p, q = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.2, 0.3])     # sampler, trainer
    tokens = np.repeat([0, 1, 2], [7, 2, 1])
    got = mismatch(np.log(q)[tokens][None], np.log(p)[tokens][None], np.ones((1, 10)))
    exact = (p * np.log(p / q)).sum()
    assert got["k1"] == pytest.approx(exact) and got["k3"] == pytest.approx(exact), \
        "HINT: these ten tokens match the sampler's frequencies exactly, so both estimates must equal KL(sampler || trainer)."


def test_bins_use_the_trainer_probability():
    old, roll = np.log([[0.05, 0.5, 1.0, 0.1]]), np.log([[0.2, 0.5, 0.9, 0.1]])
    low, mid, high = mismatch_by_bin(old, roll, [[1, 1, 1, 0]], [0.0, 0.1, 0.4, 1.0])
    assert (low["n"], mid["n"], high["n"]) == (1, 0, 2), "HINT: bin by trainer probability, skip padding, include p = 1."
    assert low["mean_abs"] == pytest.approx(np.log(4)) and mid["k3"] is None, "HINT: an empty bin has no estimate."


def test_first_minibatch_clip_fraction():
    old, roll = np.log([[0.3, 0.1, 0.5, 0.9]]), np.log([[0.2, 0.2, 0.45, 0.1]])
    mask = [[1, 1, 1, 0]]
    assert first_minibatch_clip(old, roll, mask, 0.2, bypass=False) == 0, "HINT: numerator and denominator are the same tensor."
    assert first_minibatch_clip(old, roll, mask, 0.2, bypass=True) == pytest.approx(2 / 3), "HINT: ratios 1.5, 0.5, 1.11."
