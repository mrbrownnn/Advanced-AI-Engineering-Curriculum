"""Entropy change of a softmax policy. Numbers come from Lesson 27.2 example 3."""
import numpy as np
import pytest

from bandit import crossing_step, entropy, exact_step, predicted_dH

Z = np.log([0.7, 0.2, 0.1])


@pytest.mark.parametrize("adv, pred, exact", [([0.3, -0.7, -0.7], -0.00986, -0.00991), ([-0.1, -0.1, 0.9], 0.00321, 0.00321)])
def test_worked_example(adv, pred, exact):
    assert entropy(Z) == pytest.approx(0.80182, abs=1e-5), "HINT: nats."
    assert predicted_dH(Z, adv, 0.1) == pytest.approx(pred, abs=1e-5), "HINT: subtract the product of the means."
    assert entropy(exact_step(Z, adv, 0.1)) - entropy(Z) == pytest.approx(exact, abs=1e-5), "HINT: the step has a factor pi(a)."


def test_prediction_is_first_order():
    z = np.random.default_rng(1).normal(0, 1, 20)
    pi = np.exp(z) / np.exp(z).sum()
    adv = np.random.default_rng(2).normal(0, 1, 20)
    adv -= pi @ adv
    err = [abs(entropy(exact_step(z, adv, eta)) - entropy(z) - predicted_dH(z, adv, eta)) for eta in (0.2, 0.1)]
    assert 3.5 < err[0] / err[1] < 4.5, "HINT: halving eta should divide the error by about 4. Is a term missing?"


def test_entropy_edge_case_and_crossing():
    assert entropy([0.0, -2000.0]) == pytest.approx(0), "HINT: 0 log 0 is 0, not NaN."
    assert crossing_step([3, 2, 1, 0.5, 2], 1) == 3, "HINT: strictly below, first time."
    assert crossing_step([3, 2], 1) is None, "HINT: never crossed is not a number."
