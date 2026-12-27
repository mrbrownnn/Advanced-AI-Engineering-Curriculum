"""The adversarial game (Lesson GM1.3). You write the TODOs.

Logit > 0 means the discriminator calls the point real: D(x) = sigmoid(logit)."""
from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn

from ring import from_noise, noise


def mlp(inputs, outputs, hidden=64):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, outputs))


def discriminator_loss(real_logits, fake_logits):
    """Scalar to minimize: minus the GAN value V(D, G) on this batch.

    Average real and fake points separately. Must stay finite for logits of +-200.
    """
    raise NotImplementedError("HINT: Lesson GM1.3, V(D, G). A discriminator that always says 0.5 gives ln 4.")


def saturating_loss(fake_logits):
    """The generator's own term of V, to minimize. Not used in training; the tests compare it."""
    raise NotImplementedError("HINT: mean of ln(1 - D(G(z))). F.softplus(t) = ln(1 + e^t) keeps it finite.")


def generator_loss(fake_logits):
    """The non-saturating loss, to minimize. Used in training."""
    raise NotImplementedError("HINT: its gradient must be large when the discriminator is sure the sample is fake.")


def discriminator_step(generator, discriminator, optimizer, real, z):
    """One update of the discriminator on real points and on G(z). Returns the loss as a float.

    The generator must receive no gradient.
    """
    raise NotImplementedError("HINT: the generator is only a source of data in this step.")


def generator_step(generator, discriminator, optimizer, z):
    """One update of the generator through the discriminator. Returns the loss as a float.

    `optimizer` holds only generator parameters.
    """
    raise NotImplementedError("HINT: the gradient has to pass through the discriminator. Which parameters move?")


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
