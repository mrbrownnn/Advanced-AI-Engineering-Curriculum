"""The loss, the distance, the reverse chain with a perfect denoiser, and the guard."""
import numpy as np
import pytest
import torch

from contract import mismatches
from distance import sliced_wasserstein
from network import train
from objective import bucket_means, denoising_loss
from reverse import reverse_chain
from schedules import alpha_bar, cosine_betas, linear_betas
from toy import DATA, exact_predictor

KINDS = ("epsilon", "sample", "v_prediction")


def test_loss_uses_each_examples_own_step():
    abar = torch.tensor([0.99, 0.25])
    x0, eps, t = torch.tensor([[0.8, 0.8]] * 2), torch.tensor([[0.4, 0.4]] * 2), torch.tensor([1, 0])
    seen = {}

    def net(x, step):
        seen["x"], seen["t"] = x, step
        return torch.zeros_like(x)

    loss = denoising_loss(net, x0, t, eps, abar, "v_prediction")
    assert seen["x"][0, 0].item() == pytest.approx(0.7464, abs=1e-4) and (seen["t"] == t).all(), \
        "HINT: the network must see x_t and t, and example 0 sits at t = 1."
    assert loss.shape == (2,), "HINT: one loss per example, averaged over coordinates only."
    assert loss[0].item() == pytest.approx(0.4928 ** 2, abs=1e-3), "HINT: the target must use the same abar as x_t."
    assert loss[1].item() == pytest.approx((0.99 ** 0.5 * 0.4 - 0.1 * 0.8) ** 2, abs=1e-4), \
        "HINT: example 1 sits at another step. Look up one abar per example."


@pytest.mark.parametrize("kind", KINDS)
def test_perfect_denoiser_has_the_lowest_loss(kind):
    rng, abar = np.random.default_rng(0), alpha_bar(linear_betas())
    x0 = torch.tensor(DATA.sample(4000, rng))
    eps, t = torch.tensor(rng.standard_normal((4000, 2))), torch.full((4000,), 400)
    exact = exact_predictor(DATA, abar, kind)
    losses = [denoising_loss(lambda x, _: torch.tensor(exact(x.numpy(), 400)) * c, x0, t, eps,
                             torch.tensor(abar), kind).mean().item() for c in (0.8, 1.0, 1.2)]
    assert losses[1] == min(losses), f"{losses}. HINT: the loss compares the output with the wrong quantity."


def test_buckets():
    got = bucket_means(np.array([0, 99, 100, 999]), np.array([1.0, 3.0, 5.0, 7.0]), 1000)
    assert got[0] == 2 and got[1] == 5 and got[9] == 7, "HINT: step 99 is still in the first of ten ranges."
    assert np.isnan(got[2:9]).all(), "HINT: an empty range has no mean; 0 would read as a perfect loss."


def test_training_lowers_the_loss():
    abar = alpha_bar(linear_betas())
    before = train(DATA, abar, "epsilon", steps=4)[2].mean()
    after = train(DATA, abar, "epsilon", steps=200)[2].mean()
    assert after < 0.6 * before, "HINT: does the gradient flow through your loss into the network?"


def test_distance():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((500, 2))
    assert sliced_wasserstein(a, a[::-1]) == 0, "HINT: a cloud has no order. Sort the projections."
    many = sliced_wasserstein(a, a + [0.5, 0.0], directions=4000)
    assert many == pytest.approx(0.5 * 2 / np.pi, rel=0.03), \
        "HINT: a shift d moves each projection by |d cos(angle)|, with unit directions spread over all angles."
    assert sliced_wasserstein(a, 2 * a) > 0.3, "HINT: a change of spread is a distance too."
    assert sliced_wasserstein(a, a + 1, seed=3) == sliced_wasserstein(a, a + 1, seed=3)
    with pytest.raises(ValueError):
        sliced_wasserstein(a, a[:100])


@pytest.mark.parametrize("betas", [linear_betas, cosine_betas])
@pytest.mark.parametrize("kind", KINDS)
def test_matching_contracts_reproduce_the_data(betas, kind):
    T = 200
    b = linear_betas(T, 5e-4, 0.1) if betas is linear_betas else cosine_betas(T)
    x = reverse_chain(exact_predictor(DATA, alpha_bar(b), kind), b, kind, 2000, np.random.default_rng(0))
    ref = DATA.sample(2000, np.random.default_rng(1))
    assert DATA.near_mode(x) > 0.9 and sliced_wasserstein(x, ref) < 0.06, \
        "HINT: the denoiser here is perfect, so any error is in a conversion, the score or the schedule."


GOOD = {"num_train_timesteps": 1000, "beta_schedule": "linear", "prediction_type": "epsilon", "data_range": (-1, 1)}


def test_guard():
    assert mismatches(GOOD, {**GOOD, "first_timestep": 999}) == []
    assert mismatches(GOOD, {**GOOD, "first_timestep": 980}) == ["first_timestep"], \
        "HINT: leading spacing with 50 steps starts at 980. Has the model seen pure noise there?"
    bad = {**GOOD, "prediction_type": "v_prediction", "beta_schedule": "cosine", "first_timestep": 999}
    assert mismatches(GOOD, bad) == ["beta_schedule", "prediction_type"], "HINT: report every bad field, in order."


def test_guard_does_not_guess():
    silent = {k: v for k, v in GOOD.items() if k != "prediction_type"}
    assert mismatches(silent, {**silent, "first_timestep": 999}) == ["prediction_type"], \
        "HINT: two missing values are equal. Does that make the pair safe?"
    assert mismatches(silent, {**GOOD, "first_timestep": 999}) == ["prediction_type"]
    no_steps = {**GOOD, "num_train_timesteps": None}
    assert mismatches(no_steps, {**GOOD, "first_timestep": 999}) == ["num_train_timesteps", "first_timestep"], \
        "HINT: without the training length, nobody knows which step is the last."
    assert "first_timestep" in mismatches(GOOD, dict(GOOD)), "HINT: a start that nobody recorded is unknown."
