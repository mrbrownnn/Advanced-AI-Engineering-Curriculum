"""KL estimates and KL placement. Numbers come from Lesson 27.4."""
import numpy as np
import pytest

from objective import advantages, kl_k1, kl_k3


def test_kl_estimates_worked_number():
    assert kl_k1(0.0, np.log(1.1)) == pytest.approx(-0.0953, abs=1e-4), "HINT: log of policy over reference."
    assert kl_k3(0.0, np.log(1.1)) == pytest.approx(0.0047, abs=1e-4), "HINT: u - 1 - log u."


def test_both_estimates_average_to_the_exact_kl():
    p, q = np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.3, 0.5])
    exact = (p * np.log(p / q)).sum()
    assert p @ kl_k1(np.log(p), np.log(q)) == pytest.approx(exact), "HINT: KL(policy || reference), sampled from the policy."
    assert p @ kl_k3(np.log(p), np.log(q)) == pytest.approx(exact), "HINT: E[u] = 1 under the policy."
    assert (kl_k3(np.log(p), np.log(q)) >= 0).all(), "HINT: log u <= u - 1."


def test_kl_in_reward_worked_example():
    kl, mask = np.array([[1.0, 1.0, 99.0], [4.0, 3.0, 3.0]]), np.array([[1, 1, 0], [1, 1, 1]])
    assert np.allclose(advantages([1, 1], [0, 0], kl, mask, 0.0), 0), "HINT: beta = 0 leaves an all-correct group at zero."
    assert np.allclose(advantages([1, 1], [0, 0], kl, mask, 0.05), [0.7071, -0.7071], atol=1e-4), \
        "HINT: Lesson 27.4 example 3. Sum over real tokens, then normalize."


def test_a_tiny_beta_still_gives_unit_advantages():
    kl, mask = np.array([[2.0], [10.0]]), np.ones((2, 1))
    assert np.allclose(np.abs(advantages([1, 1], [5, 5], kl, mask, 0.005)), 0.7071, atol=1e-3), \
        "HINT: what does dividing by the std do to a small difference?"


def test_groups_do_not_mix():
    kl, mask = np.array([[2.0], [0.0], [10.0], [0.0]]), np.ones((4, 1))
    got = advantages([1, 1, 1, 0], [0, 1, 0, 1], kl, mask, 0.05)
    assert np.allclose(got, [0.7071, 0.7071, -0.7071, -0.7071], atol=1e-4), "HINT: normalize per prompt."
