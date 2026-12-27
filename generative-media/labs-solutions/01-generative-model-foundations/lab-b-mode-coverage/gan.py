"""The adversarial game (Lesson GM1.3). Reference."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ring import from_noise, noise


def mlp(inputs, outputs, hidden=64):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, outputs))


def discriminator_loss(real_logits, fake_logits):
    return F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()


def saturating_loss(fake_logits):
    return -F.softplus(fake_logits).mean()


def generator_loss(fake_logits):
    return F.softplus(-fake_logits).mean()


def discriminator_step(generator, discriminator, optimizer, real, z):
    loss = discriminator_loss(discriminator(real), discriminator(generator(z).detach()))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def generator_step(generator, discriminator, optimizer, z):
    loss = generator_loss(discriminator(generator(z)))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def train_gan(seed=0, lr_g=1e-3, lr_d=1e-3, d_steps=1, steps=3000, batch=128, every=500, on_checkpoint=None):
    """Provided. Calls on_checkpoint(step, sampler) every `every` generator steps; returns the generator."""
    torch.manual_seed(seed)
    generator, discriminator = mlp(4, 2), mlp(2, 1)
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    gen = torch.Generator().manual_seed(1000 + seed)
    for step in range(1, steps + 1):
        for _ in range(d_steps):
            discriminator_step(generator, discriminator, opt_d, from_noise(noise(batch, gen)), noise(batch, gen))
        generator_step(generator, discriminator, opt_g, noise(batch, gen))
        if on_checkpoint and step % every == 0:
            on_checkpoint(step, generator)
    return generator
