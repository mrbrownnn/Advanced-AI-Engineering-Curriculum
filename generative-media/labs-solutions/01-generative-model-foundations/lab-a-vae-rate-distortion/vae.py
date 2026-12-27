"""The ELBO and the instruments that read it (Lesson GM1.2). Reference.

All terms are in nats. `logvar` means ln(sigma^2) everywhere.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gaussian_kl(mu, logvar):
    return 0.5 * (mu**2 + logvar.exp() - 1 - logvar)


def reparameterize(mu, logvar, eps):
    return mu + (0.5 * logvar).exp() * eps


def reconstruction_nll(logits, x):
    return F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(-1)


def kl_weight(step, beta, warmup_steps):
    return beta if warmup_steps == 0 else beta * min(1.0, step / warmup_steps)


def training_loss(nll, kl, weight):
    return (nll + weight * kl.sum(-1)).mean()


def elbo(nll, kl):
    return -(nll + kl.sum(-1)).mean()


def bits_per_dim(nll_nats, dims, bin_width=None):
    correction = 0.0 if bin_width is None else -dims * math.log(bin_width)
    return (nll_nats + correction) / (dims * math.log(2))


def active_units(kl, threshold=0.01):
    return int((kl.mean(0) >= threshold).sum())


def resample_effect(decoder, x, z, z_other):
    now, other = decoder(z, x), decoder(z_other, x)
    change = (torch.sigmoid(now) - torch.sigmoid(other)).abs().mean()
    cost = (reconstruction_nll(other, x) - reconstruction_nll(now, x)).mean()
    return float(change), float(cost)
