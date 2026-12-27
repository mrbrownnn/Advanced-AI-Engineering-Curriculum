"""Paired intervals and the step-count decision."""
import numpy as np
import pytest

from frontier import paired_interval, smallest_steps


def test_interval_by_hand():
    mean, low, high = paired_interval([3.0, 5.0, 7.0], [1.0, 4.0, 4.0])      # differences 2, 1, 3
    assert mean == pytest.approx(2.0)
    assert high - mean == pytest.approx(mean - low) == pytest.approx(4.3027 * 1 / 3 ** 0.5, abs=1e-3), \
        "HINT: three seeds leave two degrees of freedom; use the sample standard deviation."


def test_pairing_removes_the_shared_part():
    seed_effect = np.random.default_rng(0).normal(0, 1, 6)
    noise = np.array([1, -1, 1, -1, 1, -1]) * 0.01
    mean, low, high = paired_interval(seed_effect + 0.1 + noise, seed_effect)
    assert mean == pytest.approx(0.1) and high - low < 0.05, "HINT: subtract within a seed before you take a spread."


BASE = np.array([0.020, 0.030, 0.025, 0.035])
STEADY = np.array([1, -1, 1, -1]) * 1e-4


def test_walk_down_until_the_loss_shows():
    table = {1000: BASE, 100: BASE + STEADY, 20: BASE + 0.004 + STEADY, 5: BASE + 0.2 + STEADY}
    assert smallest_steps(table, 0.01) == 20
    assert smallest_steps(table, 0.001) == 100, "HINT: compare with the tolerance the caller gives."
    assert smallest_steps({5: BASE + 1, 1000: BASE}, 0.01) == 1000, "HINT: nothing passed, so keep the reference."


def test_wide_interval_is_not_a_pass():
    wild = BASE + np.array([0.05, -0.05, 0.05, -0.05])
    assert smallest_steps({1000: BASE, 50: wild}, 0.01) == 1000, "HINT: the mean loss is 0, but what does the high end say?"


def test_lucky_small_count_is_ignored():
    table = {1000: BASE, 50: BASE + 0.1, 10: BASE + STEADY}
    assert smallest_steps(table, 0.01) == 1000, "HINT: stop at the first failure on the way down."


def test_better_than_reference_passes():
    assert smallest_steps({1000: BASE, 50: BASE - 0.005 + STEADY}, 0.001) == 50, "HINT: the test is one-sided: only a loss matters."
