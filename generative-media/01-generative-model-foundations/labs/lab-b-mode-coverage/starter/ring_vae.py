"""A VAE for 2-D points. Provided; it uses gaussian_kl and reparameterize from your Lab A.

The decoder is N(mean(z), s^2 I) with one learned s for the whole model. A sample from the
model includes that decoder noise. Leaving it out would sample a different model.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from gan import mlp
from ring import from_noise, noise
from vae import gaussian_kl, reparameterize

LATENT = 2


class RingVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = mlp(2, 2 * LATENT), mlp(LATENT, 2)
        self.log_s = nn.Parameter(torch.zeros(()))

    def loss(self, x, eps):
        """Mean negative ELBO in nats."""
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        error = (x - self.decoder(reparameterize(mu, logvar, eps))) ** 2
        nll = (0.5 * error / (2 * self.log_s).exp() + self.log_s + 0.5 * math.log(2 * math.pi)).sum(-1)
        return (nll + gaussian_kl(mu, logvar).sum(-1)).mean()

    def forward(self, z):
        """Model samples from noise of shape (n, 4): two columns are the latent, two the decoder noise."""
        return self.decoder(z[:, :LATENT]) + self.log_s.exp() * z[:, LATENT:]


def train_vae(seed=0, lr=1e-3, steps=3000, batch=128, every=500, on_checkpoint=None):
    torch.manual_seed(seed)
    model = RingVAE()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(1000 + seed)
    for step in range(1, steps + 1):
        loss = model.loss(from_noise(noise(batch, gen)), torch.randn(batch, LATENT, generator=gen))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if on_checkpoint and step % every == 0:
            on_checkpoint(step, model)
    return model
