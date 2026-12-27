"""The terms of the ELBO: closed forms, units, and gradients."""
import math

import pytest
import torch

from vae import bits_per_dim, elbo, gaussian_kl, kl_weight, reconstruction_nll, reparameterize, training_loss

MU, LOGVAR = torch.tensor([[0.5, -1.0]]), torch.tensor([[0.0, 2 * math.log(0.5)]])


def test_kl_worked_example_per_dimension():
    kl = gaussian_kl(MU, LOGVAR)
    assert kl.shape == (1, 2), "HINT: keep one value per image and dimension."
    assert kl[0].tolist() == pytest.approx([0.125, 0.8181], abs=1e-4), \
        "HINT: Lesson GM1.2 worked example. The input is ln(sigma^2), not ln(sigma)."


def test_kl_is_zero_only_at_the_prior():
    assert float(gaussian_kl(torch.zeros(1, 1), torch.zeros(1, 1))) == 0.0, "HINT: q equals the prior here."
    for mu, logvar in ((0.3, 0.0), (0.0, 1.0), (0.0, -1.0)):
        assert float(gaussian_kl(torch.tensor([[mu]]), torch.tensor([[logvar]]))) > 0, \
            "HINT: any move away from N(0, 1) costs rate."


def test_kl_agrees_with_monte_carlo():
    eps = torch.randn(200_000, 2, generator=torch.Generator().manual_seed(0))
    z = reparameterize(MU, LOGVAR, eps)
    q = torch.distributions.Normal(MU, torch.tensor([[1.0, 0.5]]))
    estimate = (q.log_prob(z) - torch.distributions.Normal(0.0, 1.0).log_prob(z)).sum(-1).mean()
    assert float(estimate) == pytest.approx(float(gaussian_kl(MU, LOGVAR).sum()), abs=0.02), \
        "HINT: either the samples do not follow N(mu, sigma^2) or the closed form is wrong."


def test_reparameterized_sample_has_the_right_spread_and_gradient():
    logvar = LOGVAR.clone().requires_grad_()
    z = reparameterize(MU, logvar, torch.tensor([[2.0, 2.0]]))
    assert z[0].tolist() == pytest.approx([2.5, 0.0]), "HINT: sigma is (1.0, 0.5) here."
    z.sum().backward()
    assert logvar.grad is not None and logvar.grad.abs().min() > 0, \
        "HINT: the gradient must reach the variance through the sample."


def test_reconstruction_is_a_sum_over_pixels():
    x = torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    nll = reconstruction_nll(torch.zeros(2, 4), x)
    assert nll.tolist() == pytest.approx([4 * math.log(2)] * 2), \
        "HINT: a fair coin per pixel costs ln 2 per pixel. Averaging pixels silently multiplies beta."
    assert float(reconstruction_nll(torch.tensor([[-200.0]]), torch.ones(1, 1))) == pytest.approx(200.0), \
        "HINT: compute it from logits; sigmoid followed by log overflows."


def test_annealing_schedule():
    assert [kl_weight(s, 2.0, 10) for s in (0, 5, 10, 99)] == pytest.approx([0.0, 1.0, 2.0, 2.0]), \
        "HINT: linear to beta, then constant."
    assert kl_weight(0, 2.0, 0) == 2.0, "HINT: no warm-up means full weight from the first step."


def test_loss_and_elbo():
    nll, kl = torch.tensor([10.0, 20.0]), torch.tensor([[1.0, 2.0], [0.0, 3.0]])
    assert float(training_loss(nll, kl, 4.0)) == pytest.approx(27.0), \
        "HINT: the weight multiplies the whole rate of an image; then average over images."
    assert float(elbo(nll, kl)) == pytest.approx(-18.0), \
        "HINT: the ELBO is a bound on log p(x), so its sign and its KL weight are fixed."


def test_bits_per_dim():
    assert bits_per_dim(7000.0, 3072) == pytest.approx(3.287, abs=1e-3), "HINT: nats to bits, per dimension."
    assert bits_per_dim(-10034.8, 3072, 1 / 256) == pytest.approx(3.287, abs=1e-3), \
        "HINT: a density needs the bin volume. Lesson GM1.1, bpd worked example."
    for low, high in ((0, 1), (-1, 1)):
        uniform_nll = 10 * math.log(high - low)
        assert bits_per_dim(uniform_nll, 10, (high - low) / 256) == pytest.approx(8.0), \
            "HINT: the answer must not depend on how pixels were rescaled."
