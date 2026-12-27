"""BREAK: starter/bugged_sampler.py matches the full chain and is wrong elsewhere.

Needs your samplers.py. Measure it, find the cause, and fix it in place.
"""
import numpy as np
import pytest

from bugged_sampler import AncestralSampler
from samplers import sample, timesteps
from toy import Mixture, exact_predictor

BETAS = np.linspace(1e-4, 0.02, 1000)          # DDPM's linear schedule
ABAR = np.cumprod(1 - BETAS)
WIDE = Mixture(np.array([[0.0, 0.0]]), np.array([1.0]), 0.5)
HINT = ("HINT: this service and your sample() with eta = 1 describe the same process. Take one move, fix x_t, "
        "and compare the mean and the spread of the result at several move lengths.")


@pytest.mark.parametrize("n", [1000, 100, 20])
def test_service_agrees_with_your_stochastic_sampler(n):
    steps, predict = timesteps(1000, n, "trailing"), exact_predictor(WIDE, ABAR)
    z = np.random.default_rng(0).standard_normal((4000, 2))
    want = sample(predict, "epsilon", ABAR, steps, 1.0, z, np.random.default_rng(1))[0]
    got = AncestralSampler(BETAS, "epsilon").run(predict, z, steps, np.random.default_rng(1))
    assert got.std() == pytest.approx(want.std(), rel=0.03), \
        f"{n} steps: spread {got.std():.3f}, your eta = 1 sampler gives {want.std():.3f}. {HINT}"


def test_service_still_ends_without_noise():
    service = AncestralSampler(BETAS, "epsilon")
    x = np.ones((3, 2))
    a, b = (service.step(exact_predictor(WIDE, ABAR), x, 19, None, np.random.default_rng(s)) for s in (0, 1))
    assert (a == b).all(), "HINT: the move to the clean end adds no noise."
