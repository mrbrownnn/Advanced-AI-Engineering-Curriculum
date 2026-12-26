"""Unbiased is an equality here. The tests use random tables, not the lab fixture."""
import numpy as np
import pytest

from enumeration import compare, estimator_moments, true_gradient
from estimators import gae, group_adv, loo_adv
from tiny_policy import MAX_LEN, all_responses, exact_values, objective

RNG = np.random.default_rng(5)
THETA = RNG.normal(0, 0.6, (7, 3))
REWARD = {y.tokens: float(r) for y, r in zip(all_responses(), RNG.random(15))}


def spread(fn):
    return lambda members, scores: np.repeat(np.asarray(fn(scores))[:, None], MAX_LEN, axis=1)


def zeros(s):
    return np.zeros(len(s), int)


RAW = spread(lambda s: s)
CENTERED = spread(lambda s: group_adv(s, zeros(s), std_kind="none"))
STD = spread(lambda s: group_adv(s, zeros(s)))
LOO = spread(lambda s: loo_adv(s, zeros(s)))


def critic(values, lam):
    def advantage(members, scores):
        r, v, m = (np.zeros((len(members), MAX_LEN)) for _ in range(3))
        for i, y in enumerate(members):
            n = len(y.tokens)
            m[i, :n], v[i, :n], r[i, n - 1] = 1, np.asarray(values)[list(y.states)], scores[i]
        return gae(r, v, m, 1.0, lam)
    return advantage


def test_true_gradient_matches_finite_differences():
    got, h = true_gradient(THETA, REWARD), 1e-5
    for i in np.ndindex(THETA.shape):
        d = np.zeros_like(THETA)
        d[i] = h
        want = (objective(THETA + d, REWARD) - objective(THETA - d, REWARD)) / (2 * h)
        assert np.isclose(got[i], want, atol=1e-8), f"theta{i}: HINT: sum over all 15 responses, weighted by probability."


def test_unbiased_estimators_are_exact():
    truth = true_gradient(THETA, REWARD)
    for name, adv, g in (("raw", RAW, 1), ("raw", RAW, 2), ("leave-one-out", LOO, 2), ("leave-one-out", LOO, 3)):
        mean, var = estimator_moments(THETA, REWARD, g, adv, "seq-mean-token-sum")
        assert np.allclose(mean, truth, atol=1e-12), f"{name}, G={g}: HINT: group probability is a product. Check the weights."
        assert var > 0, "HINT: variance is E|g|^2 minus |E g|^2."


def test_group_mean_shrinks_by_a_known_factor():
    truth = true_gradient(THETA, REWARD)
    for g in (2, 3):
        mean, _ = estimator_moments(THETA, REWARD, g, CENTERED, "seq-mean-token-sum")
        assert np.allclose(mean, truth * (g - 1) / g, atol=1e-12), \
            "HINT: a response is part of its own group mean. What does that cost on average?"


def test_variance_of_independent_groups():
    _, one = estimator_moments(THETA, REWARD, 1, RAW, "seq-mean-token-sum")
    _, two = estimator_moments(THETA, REWARD, 2, RAW, "seq-mean-token-sum")
    assert np.isclose(two, one / 2), "HINT: with no baseline, a group of two is the average of two independent draws."


@pytest.mark.parametrize("adv, mode", [(STD, "seq-mean-token-sum"), (RAW, "seq-mean-token-mean"), (RAW, "token-mean")])
def test_std_and_length_weights_change_the_direction(adv, mode):
    mean, _ = estimator_moments(THETA, REWARD, 2, adv, mode)
    assert compare(mean, true_gradient(THETA, REWARD))["residual"] > 0.01, \
        "HINT: this estimator should not be a rescaled gradient. Did the mode reach token_weights?"


def test_critic_bias_depends_on_lambda():
    truth, exact = true_gradient(THETA, REWARD), exact_values(THETA, REWARD)
    rough = exact + RNG.normal(0, 0.3, 7)

    def mean(values, lam):
        return estimator_moments(THETA, REWARD, 1, critic(values, lam), "seq-mean-token-sum")[0]
    assert np.allclose(mean(rough, 1.0), truth, atol=1e-12), "HINT: with lambda = 1 any critic is only a baseline."
    assert np.allclose(mean(exact, 0.0), truth, atol=1e-12), "HINT: with an exact critic lambda does not matter."
    assert not np.allclose(mean(rough, 0.0), truth, atol=1e-3), "HINT: lambda = 0 trusts the critic. Is the critic used?"


def test_compare():
    t = np.array([[3.0, 4.0]])
    assert compare(2 * t, t) == pytest.approx({"cosine": 1, "scale": 2, "residual": 0}), "HINT: a pure rescale."
    assert compare(np.array([[7.0, 1.0]]), t) == pytest.approx({"cosine": 0.5 ** 0.5, "scale": 1, "residual": 1}), \
        "HINT: residual is measured in units of |truth|."
