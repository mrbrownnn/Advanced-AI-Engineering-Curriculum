"""Seeded training and held-out evaluation. Provided; it calls your vae.py."""
from __future__ import annotations

import torch

from networks import DECODERS, Encoder
from strokes import strokes
from vae import (active_units, elbo, gaussian_kl, kl_weight, reconstruction_nll, reparameterize,
                 resample_effect, training_loss)

torch.set_num_threads(1)
TRAIN_SEED, TEST_SEED = 0, 1


def train(decoder="mlp", beta=1.0, latent=16, warmup_steps=0, seed=0, steps=2000, batch=64, lr=2e-3):
    """Train one VAE. Returns (encoder, decoder, history); history has one row per 100 steps."""
    torch.manual_seed(seed)
    enc, dec = Encoder(latent), DECODERS[decoder](latent)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=lr)
    data, history = strokes(8192, TRAIN_SEED), []
    for step in range(steps):
        x = data[torch.randint(len(data), (batch,))]
        mu, logvar = enc(x)
        z = reparameterize(mu, logvar, torch.randn_like(mu))
        nll, kl = reconstruction_nll(dec(z, x), x), gaussian_kl(mu, logvar)
        weight = kl_weight(step, beta, warmup_steps)
        opt.zero_grad()
        training_loss(nll, kl, weight).backward()
        opt.step()
        if (step + 1) % 100 == 0:
            history.append({"step": step + 1, "weight": weight, "nll": nll.mean().item(),
                            "rate": kl.sum(-1).mean().item()})
    return enc, dec, history


@torch.no_grad()
def evaluate(enc, dec, n=2048, seed=123):
    """Held-out terms with fixed evaluation noise, in nats per image."""
    x, gen = strokes(n, TEST_SEED), torch.Generator().manual_seed(seed)
    mu, logvar = enc(x)
    z = reparameterize(mu, logvar, torch.randn(mu.shape, generator=gen))
    nll, kl = reconstruction_nll(dec(z, x), x), gaussian_kl(mu, logvar)
    change, cost = resample_effect(dec, x, z, torch.randn(mu.shape, generator=gen))
    return {"elbo": float(elbo(nll, kl)), "nll": nll.mean().item(), "rate": kl.sum(-1).mean().item(),
            "kl_per_dim": [round(v, 5) for v in kl.mean(0).tolist()], "active": active_units(kl),
            "latent": mu.shape[1], "resample_change": change, "resample_cost": cost}


@torch.no_grad()
def sample(dec, latent, n=6, seed=7):
    """Images from the prior with fixed noise. Pixel by pixel, so it is right for both decoders."""
    gen = torch.Generator().manual_seed(seed)
    z, x = torch.randn(n, latent, generator=gen), torch.zeros(n, 64)
    u = torch.rand(n, 64, generator=gen)
    for i in range(64):
        x[:, i] = (u[:, i] < torch.sigmoid(dec(z, x)[:, i])).float()
    return x
