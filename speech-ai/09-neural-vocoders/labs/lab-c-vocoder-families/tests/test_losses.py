"""The adversarial objective against Lesson 9.4."""
import numpy as np
import pytest

from losses import budget, discriminator_loss, feature_loss, generator_loss, period_grid

ONE, ZERO = np.ones((2, 7)), np.zeros((2, 3))


def test_least_squares_targets():
    assert discriminator_loss([ONE, ONE[:, :3]], [ZERO, ZERO]) == 0, "HINT: real scores of 1 and fake of 0 are perfect."
    assert discriminator_loss([ZERO], [ONE]) == pytest.approx(2), "HINT: both terms count."
    assert generator_loss([ONE, ONE]) == 0 and generator_loss([ZERO] * 8) == pytest.approx(8), \
        "HINT: sum over the 8 sub-discriminators, average inside each."


def test_feature_loss_returns_the_internal_constant():
    real = [[np.zeros(4), np.zeros(10)], [np.zeros(3)]]
    fake = [[np.full(4, 0.5), np.full(10, 0.25)], [np.full(3, -0.75)]]
    assert feature_loss(real, fake) == pytest.approx(2 * 1.5), \
        "HINT: per layer an average, so a large layer weighs no more. Then search the return line for a constant."


def test_budget_of_the_worked_example():
    returned = feature_loss([[np.zeros(5)]], [[np.full(5, 1.5)]])
    hifi, light = budget(3.0, returned, 0.40, 45), budget(3.0, returned, 0.40, 15)
    assert hifi == pytest.approx({"total": 24.0, "mel_share": 0.75}), "HINT: did you apply the 2 twice?"
    assert light == pytest.approx({"total": 12.0, "mel_share": 0.5})
    assert budget(3.0, returned, 0.25, 45)["mel_share"] == pytest.approx(0.652, abs=5e-4)


def test_period_grid():
    x = np.arange(8192.0)
    assert [len(period_grid(x, p)) for p in (2, 3, 5, 7, 11)] == [4096, 2731, 1639, 1171, 745], \
        "HINT: pad up to a multiple of the period; never drop samples."
    grid = period_grid(np.sin(2 * np.pi * np.arange(100) / 5), 5)
    assert np.ptp(grid, axis=0).max() < 1e-9, "HINT: a tone of period 5 must be constant down each column."
    assert period_grid(np.arange(7.0), 5)[1].tolist() == [5, 6, 5, 4, 3], "HINT: reflect without repeating the edge."
