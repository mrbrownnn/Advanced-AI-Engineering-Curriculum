"""Spacing, one step by hand, and the chain. Uses your LAB A targets.py."""
import numpy as np
import pytest

from samplers import ddim_sigma, ddim_step, sample, timesteps
from toy import DATA, Mixture, exact_predictor

BETAS = np.linspace(1e-4, 0.02, 1000)          # DDPM's linear schedule
ABAR = np.cumprod(1 - BETAS)
HSIGMA = "HINT: recompute sigma from the alpha-bar pair of this move."


def test_spacing_follows_the_source_trace():
    lead, trail, lin = (timesteps(1000, 50, s) for s in ("leading", "trailing", "linspace"))
    assert (lead[0], lead[-1]) == (980, 0), "HINT: leading never reaches the noisiest step."
    assert (trail[0], trail[-1]) == (999, 19), "HINT: trailing starts at the last trained step."
    assert (lin[0], lin[-1]) == (999, 0), "HINT: linspace includes both ends."
    assert timesteps(1000, 1, "trailing") == [999] and timesteps(1000, 1, "linspace") == [999]
    assert timesteps(1000, 3, "trailing") == [999, 666, 332], "HINT: round before you subtract 1."
    for s in ("leading", "trailing", "linspace"):
        for n in (1, 7, 50, 1000):
            steps = timesteps(1000, n, s)
            assert len(steps) == n and all(isinstance(t, int) for t in steps), f"{s}, n={n}"
            assert all(a > b for a, b in zip(steps, steps[1:])), "HINT: sampling goes from noisy to clean."
        assert timesteps(1000, 1000, s) == list(range(999, -1, -1)), "HINT: with n = T every spacing agrees."


def test_spacing_rejects_nonsense():
    for bad in ((1000, 50, "even"), (1000, 0, "leading"), (10, 11, "trailing")):
        with pytest.raises(ValueError):
            timesteps(*bad)


def test_worked_step():
    assert ddim_step(0.8, 0.4, 0.25, 0.5, 0.0, 0.0) == pytest.approx(0.8485, abs=1e-4), \
        "HINT: Lesson GM2.3 worked example. Both coefficients use the NEXT alpha-bar."
    assert ddim_step(0.8, 0.4, 0.25, 1.0, 1.0, 123.0) == pytest.approx(0.8), "HINT: the clean end adds no noise."


def test_full_noise_matches_the_ancestral_variance():
    for t in (1, 500, 999):
        want = BETAS[t] * (1 - ABAR[t - 1]) / (1 - ABAR[t])
        assert ddim_sigma(ABAR[t], ABAR[t - 1], 1.0) ** 2 == pytest.approx(want), HSIGMA
    assert ddim_sigma(0.25, 0.5, 0.5) == pytest.approx(0.5 * ddim_sigma(0.25, 0.5, 1.0)), "HINT: eta scales sigma, not its square."


@pytest.mark.parametrize("eta", [0.0, 0.4, 1.0])
def test_every_eta_keeps_the_noise_level(eta):
    """With true x0 and true noise, a move must land on the next noise level exactly."""
    a_t, a_next = ABAR[800], ABAR[300]
    old = ddim_step(0.0, 1.0, a_t, a_next, eta, 0.0)
    new = ddim_step(0.0, 0.0, a_t, a_next, eta, 1.0)
    assert old ** 2 + new ** 2 == pytest.approx(1 - a_next), "HINT: new noise must replace old noise, not add to it."
    assert ddim_step(1.0, 0.0, a_t, a_next, eta, 0.0) ** 2 == pytest.approx(a_next)


def test_chain_calls_the_network_as_planned():
    calls = []

    def predict(x, t):
        calls.append(t)
        return np.zeros_like(x)

    start = np.ones((4, 2))
    steps = timesteps(1000, 20, "trailing")
    x, nfe = sample(predict, "epsilon", ABAR, steps, 0.0, start, None)
    assert calls == steps and nfe == 20, "HINT: one call per listed step, at that step's index."
    assert (start == 1).all(), "HINT: the caller reuses its starting noise for the next setting."
    # With zero predicted noise each move only rescales, so the chain ends at start / sqrt(abar[999]).
    assert x == pytest.approx(start / ABAR[999] ** 0.5), "HINT: which alpha-bar does the last move go to?"


@pytest.mark.parametrize("kind", ["epsilon", "v_prediction"])
def test_deterministic_chain_solves_a_gaussian(kind):
    """For one Gaussian the exact map from noise to data is a line, so the answer is known."""
    one = Mixture(np.array([[0.4, -0.3]]), np.array([1.0]), 0.2)
    z = np.random.default_rng(0).standard_normal((500, 2))
    x, _ = sample(exact_predictor(one, ABAR, kind), kind, ABAR, timesteps(1000, 1000, "trailing"), 0.0, z, None)
    assert np.abs(x - (one.centers[0] + 0.2 * z)).max() < 0.02, "HINT: is the last move's target level 1?"


def test_noise_is_used_only_when_asked():
    predict, steps = exact_predictor(DATA, ABAR), timesteps(1000, 20, "trailing")
    z = np.random.default_rng(0).standard_normal((300, 2))
    run = lambda eta, seed: sample(predict, "epsilon", ABAR, steps, eta, z, np.random.default_rng(seed))[0]
    assert (run(0.0, 1) == run(0.0, 2)).all(), "HINT: with eta = 0 the start decides everything."
    assert (run(1.0, 1) == run(1.0, 1)).all() and np.abs(run(1.0, 1) - run(1.0, 2)).max() > 0.1, \
        "HINT: with eta = 1 each step draws fresh noise from rng."
