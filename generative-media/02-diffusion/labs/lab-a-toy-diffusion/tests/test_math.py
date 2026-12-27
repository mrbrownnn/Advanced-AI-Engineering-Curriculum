"""Schedules, targets and conversions against the README's worked numbers."""
import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from schedules import add_noise, alpha_bar, cosine_betas, linear_betas, snr
from targets import make_target, score_from_eps, to_x0_eps

KINDS = ("epsilon", "sample", "v_prediction")
HABAR = "HINT: is alpha-bar a product, does it fall at every step, and is alpha_bar[0] == 1 - betas[0]?"
HROOT = "HINT: did you use alpha-bar where its square root is needed, or the reverse? Try alpha-bar = 1."


def test_linear_schedule_endpoint():
    b = linear_betas()
    assert len(b) == 1000 and b[0] == pytest.approx(1e-4) and b[-1] == pytest.approx(0.02)
    assert b.sum() == pytest.approx(10.05), "HINT: both ends are included."
    abar = alpha_bar(b)
    assert abar[0] == pytest.approx(1 - b[0]) and (np.diff(abar) < 0).all(), HABAR
    assert 3.5e-5 < abar[-1] < 4.5e-5, HABAR


def test_cosine_schedule_shape():
    b = cosine_betas()
    abar = alpha_bar(b)
    assert len(b) == 1000 and b.max() == pytest.approx(0.999), "HINT: only the last step needs the clip."
    assert (b[:-1] < 0.999).all() and (np.diff(abar) < 0).all(), HABAR
    assert 0.99 < abar[0] < 1, "HINT: index 0 is t = 1, so one step of noise is already there."
    f = lambda t: np.cos((t / 1000 + 0.008) / 1.008 * np.pi / 2) ** 2
    for t in (1, 250, 500, 999):
        assert abar[t - 1] == pytest.approx(f(t) / f(0)), f"README step t={t}. HINT: off by one in the ratio?"
    assert abar[-1] < 1e-8 and alpha_bar(linear_betas())[-1] > 1e-5, "HINT: compare the two terminal values."


def test_one_noised_value():
    x = add_noise(0.8, 0.4, 0.25)
    assert x == pytest.approx(0.7464, abs=1e-4), HROOT
    assert snr(0.25) == pytest.approx(1 / 3), "HINT: SNR is a ratio of variances."
    assert make_target("v_prediction", 0.8, 0.4, 0.25) == pytest.approx(-0.4928, abs=1e-4), HROOT


def test_closed_form_equals_the_chain():
    """Push mean and variance through the one-step rule and compare with the closed form."""
    betas = linear_betas(50, 1e-3, 0.2)
    mean, var = 1.0, 0.0
    for b, a in zip(betas, alpha_bar(betas)):
        mean, var = np.sqrt(1 - b) * mean, (1 - b) * var + b
        assert add_noise(1.0, 0.0, a) == pytest.approx(mean), HROOT
        assert add_noise(0.0, 1.0, a) ** 2 == pytest.approx(var), HROOT


@settings(max_examples=100, deadline=None)
@given(st.sampled_from(KINDS), st.floats(1e-3, 0.999), st.floats(-3, 3), st.floats(-3, 3))
def test_round_trip(kind, abar, x0, eps):
    got = to_x0_eps(kind, make_target(kind, x0, eps, abar), add_noise(x0, eps, abar), abar)
    assert got == (pytest.approx(x0, abs=1e-6), pytest.approx(eps, abs=1e-6)), f"{kind}, abar={abar}. {HROOT}"


def test_v_works_at_both_ends():
    assert to_x0_eps("v_prediction", -0.8, 0.4, 0.0) == (pytest.approx(0.8), pytest.approx(0.4)), \
        "HINT: at zero terminal SNR x_t is pure noise and v = -x0."
    assert to_x0_eps("v_prediction", 0.4, 0.8, 1.0) == (pytest.approx(0.8), pytest.approx(0.4)), HROOT
    assert to_x0_eps("epsilon", 0.4, 0.8, 1.0)[0] == pytest.approx(0.8), "HINT: with no noise, x0 is x_t."


def test_error_amplification_and_hidden_weight():
    x_t = add_noise(0.8, 0.4, 0.25)
    assert to_x0_eps("epsilon", 0.5, x_t, 0.25)[0] == pytest.approx(0.6268, abs=1e-4), HROOT
    rng = np.random.default_rng(0)
    for abar in (0.9, 0.25, 1e-3):
        x0, eps = rng.standard_normal((2, 100))
        wrong = eps + 0.1 * rng.standard_normal(100)
        x0_hat, _ = to_x0_eps("epsilon", wrong, add_noise(x0, eps, abar), abar)
        assert ((wrong - eps) ** 2).sum() == pytest.approx(snr(abar) * ((x0_hat - x0) ** 2).sum()), \
            "HINT: the eps loss is an SNR-weighted x0 loss. No clipping is allowed here."


def test_unknown_kind_is_an_error():
    for call in (lambda: make_target("eps", 1.0, 1.0, 0.5), lambda: to_x0_eps("velocity", 1.0, 1.0, 0.5)):
        with pytest.raises(ValueError):
            call()


def test_works_on_tensors():
    x0, eps, abar = torch.randn(4, 2), torch.randn(4, 2), torch.tensor([0.1, 0.4, 0.6, 0.9])[:, None]
    for kind in KINDS:
        got, _ = to_x0_eps(kind, make_target(kind, x0, eps, abar), add_noise(x0, eps, abar), abar)
        assert torch.allclose(got, x0, atol=1e-5), "HINT: plain arithmetic works for torch and numpy alike."


def test_score_is_the_gradient_of_the_log_density():
    x0, abar, h = 0.8, 0.25, 1e-5
    logp = lambda x: -(x - abar ** 0.5 * x0) ** 2 / (2 * (1 - abar))
    for eps in (0.4, -1.3):
        x = add_noise(x0, eps, abar)
        slope = (logp(x + h) - logp(x - h)) / (2 * h)
        assert score_from_eps(eps, abar) == pytest.approx(slope, rel=1e-5), \
            "HINT: check the sign first, then the scale, against this numerical slope."
