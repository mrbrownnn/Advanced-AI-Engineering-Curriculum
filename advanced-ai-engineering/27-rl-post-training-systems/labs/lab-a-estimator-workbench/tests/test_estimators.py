"""Advantages, clip regions, and token weights. Numbers come from Lessons 27.1-27.2."""
import numpy as np
import pytest

from estimators import clipped_loss, gae, group_adv, loo_adv, token_weights, whiten

ONE = np.ones((1, 3))
R, V = [[0.0, 0.0, 1.0]], [[0.5, 0.6, 0.7]]


@pytest.mark.parametrize("lam, want", [(0.0, [0.1, 0.1, 0.3]), (1.0, [0.5, 0.4, 0.3]), (0.95, [0.46575, 0.385, 0.3])])
def test_gae_worked_example(lam, want):
    assert np.allclose(gae(R, V, ONE, 1.0, lam), [want]), "HINT: Lesson 27.1 example 1. The recursion runs from the end."


def test_gae_discount_enters_twice():
    got = gae([[1.0, 2.0]], [[0.5, 0.25]], np.ones((1, 2)), 0.5, 0.5)
    assert np.allclose(got, [[1.0625, 1.75]]), "HINT: gamma discounts the next value, gamma * lambda the next advantage."


def test_gae_skips_masked_positions():
    got = gae([[0, 9, 0, 1, 9]], [[0.5, 9, 0.6, 0.7, 9]], np.array([[1, 0, 1, 1, 0]]), 1.0, 0.95)
    assert np.allclose(got, [[0.46575, 0, 0.385, 0.3, 0]]), \
        "HINT: a masked position must leave both carried numbers unchanged, also in the middle of a response."


def test_whiten_ignores_padding():
    adv, mask = np.array([[1.0, 2.0, 99.0], [4.0, 99.0, 99.0]]), np.array([[1, 1, 0], [1, 0, 0]])
    got = whiten(adv, mask)
    x = got[mask == 1]
    assert abs(x.mean()) < 1e-6 and abs((x ** 2).sum() / 2 - 1) < 1e-5, "HINT: three entries, sample std, padding excluded."
    assert (got[mask == 0] == 0).all(), "HINT: padding stays 0."


def test_group_adv_std_conventions():
    s, g = [1, 0, 0, 1], [0, 0, 0, 0]
    assert np.allclose(group_adv(s, g), [0.8660, -0.8660, -0.8660, 0.8660], atol=1e-4), "HINT: Bessel's correction."
    assert np.allclose(group_adv(s, g, std_kind="population"), [1, -1, -1, 1], atol=1e-4), "HINT: divide by N."
    assert np.allclose(group_adv(s, g, std_kind="none"), [0.5, -0.5, -0.5, 0.5]), "HINT: center only."


def test_group_adv_groups_are_interleaved_and_edge_cases():
    got = group_adv([1, 5, 0, 5, 7], [3, 1, 3, 1, 2])
    assert np.allclose(got[[0, 2]], [0.7071, -0.7071], atol=1e-4), "HINT: group by id, not by position."
    assert np.allclose(got[[1, 3]], 0), "HINT: an all-equal group carries no signal. What does eps protect?"
    assert np.isclose(got[4], 7, atol=1e-4), "HINT: the docstring defines a single-sample group."


def test_loo_baseline():
    assert np.allclose(loo_adv([1, 0, 0, 1, 7], [0, 0, 0, 0, 1]), [2 / 3, -2 / 3, -2 / 3, 2 / 3, 7]), \
        "HINT: three siblings, not four."


def clip(adv, r, eps_l=0.2, eps_h=0.2, dual=3.0):
    return clipped_loss(np.log([r]), np.zeros(1), [adv], eps_l, eps_h, dual)


@pytest.mark.parametrize("adv, r, loss, flag", [(0.866, 1.3, -1.0392, "upper"), (-0.866, 0.7, 0.6928, "lower"),
                                               (-0.866, 4.0, 2.598, "dual")])
def test_clip_worked_example(adv, r, loss, flag):
    got = clip(adv, r)
    assert np.isclose(got.loss[0], loss, atol=1e-4), "HINT: Lesson 27.1 example 3."
    assert got.grad[0] == 0, "HINT: the selected term does not depend on the policy here."
    assert [f for f in ("upper", "lower", "dual") if getattr(got, f)[0]] == [flag], "HINT: exactly one region applies."


@pytest.mark.parametrize("adv, r", [(1.0, 0.5), (1.0, 1.25), (-1.0, 1.5), (-1.0, 0.85), (1.0, 4.0), (0.0, 3.0)])
@pytest.mark.parametrize("dual", [None, 3.0])
def test_grad_is_the_slope_of_the_loss(adv, r, dual):
    h, x = 1e-6, np.log(r)
    lo, hi = (clipped_loss([x + d], [0.0], [adv], 0.2, 0.28, dual).loss[0] for d in (-h, h))
    got = clipped_loss([x], [0.0], [adv], 0.2, 0.28, dual)
    assert np.isclose(got.grad[0], (hi - lo) / (2 * h), atol=1e-4), \
        f"adv={adv}, ratio={r}: HINT: a clip that pushes the token back is not active. Derivative is with respect to log-prob."


def test_upper_width_is_separate_from_lower():
    assert not clip(1.0, 1.25, eps_h=0.28).upper[0] and clip(1.0, 1.25, eps_h=0.2).upper[0], "HINT: eps_h, not eps_l."
    assert clip(-1.0, 0.75, eps_h=0.28).lower[0], "HINT: the lower bound still uses eps_l."
    assert not clip(-1.0, 4.0, dual=None).dual[0] and clip(-1.0, 4.0, dual=None).grad[0] == pytest.approx(4), \
        "HINT: without the dual clip nothing bounds a negative advantage from above."


def lengths(*n):
    return (np.arange(max(n)) < np.array(n)[:, None]).astype(float)


def test_weights_worked_example():
    m = lengths(100, 1000)
    w = token_weights(m, "seq-mean-token-mean")
    assert np.isclose(w[0, 0], 0.005) and np.isclose(w[1, 0], 0.0005), "HINT: Lesson 27.2 example 1."
    w = token_weights(m, "token-mean")
    assert np.isclose(w[0, 0], 1 / 1100) and np.allclose(w.sum(axis=1), [1 / 11, 10 / 11]), "HINT: one global count."


def test_weights_other_modes_empty_response_and_bad_mode():
    m = lengths(2, 4, 0)
    want = {"token-sum": 1, "seq-mean-token-sum": 1 / 2, "seq-mean-token-sum-norm": 1 / 20, "token-mean": 1 / 6}
    for mode, per_token in want.items():
        w = token_weights(m, mode, horizon=10)
        assert np.allclose(w, m * per_token), f"{mode}: HINT: how many responses have tokens? Padding weighs 0."
    w = token_weights(m, "seq-mean-token-mean")
    assert np.isfinite(w).all() and np.allclose(w.sum(axis=1), [0.5, 0.5, 0]), "HINT: do not divide by an empty length."
    with pytest.raises(ValueError):
        token_weights(m, "mean")
