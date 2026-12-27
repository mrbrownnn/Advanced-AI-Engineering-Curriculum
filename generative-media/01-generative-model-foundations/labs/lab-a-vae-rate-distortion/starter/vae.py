"""The ELBO and the instruments that read it (Lesson GM1.2). You write the TODOs.

All terms are in nats. `logvar` means ln(sigma^2) everywhere. Tensors that hold one row
per image have shape (batch, ...). "Per image" means a tensor of shape (batch,).
"""
from __future__ import annotations

import math  # noqa: F401

import torch
import torch.nn.functional as F  # noqa: F401


def gaussian_kl(mu, logvar):
    """KL( N(mu, sigma^2) || N(0, 1) ) for every image and every latent dimension.

    Shape in: (batch, latent) twice. Shape out: (batch, latent). Do not sum: the
    per-dimension values are what shows a collapsed dimension.
    """
    raise NotImplementedError("HINT: the closed form in Lesson GM1.2, before the sum. What must it be at mu=0, sigma=1?")


def reparameterize(mu, logvar, eps):
    """A sample of N(mu, sigma^2) built from standard normal noise eps (same shape)."""
    raise NotImplementedError("HINT: z = mu + sigma * eps. You are given ln(sigma^2), not sigma.")


def reconstruction_nll(logits, x):
    """-log p(x | z) per image for independent Bernoulli pixels.

    logits and x: (batch, pixels). Must stay finite for logits of +-200.
    """
    raise NotImplementedError("HINT: binary cross-entropy from logits. The ELBO needs the whole image, not an average pixel.")


def kl_weight(step, beta, warmup_steps):
    """Weight of the KL term at this step: linear from 0 to beta over warmup_steps, then beta.

    warmup_steps = 0 means no annealing.
    """
    raise NotImplementedError("HINT: check step 0, the middle, and a step after the warm-up.")


def training_loss(nll, kl, weight):
    """Scalar to minimize. nll: per image. kl: (batch, latent). weight: from kl_weight."""
    raise NotImplementedError("HINT: sum over latent dimensions, average over images.")


def elbo(nll, kl):
    """Scalar: the mean ELBO per image, a lower bound on log p(x). Higher is better."""
    raise NotImplementedError("HINT: runs with different beta must be comparable. Which weight makes it a bound on log p(x)?")


def bits_per_dim(nll_nats, dims, bin_width=None):
    """Bits per dimension from the NLL of one image in nats.

    bin_width None: nll_nats already belongs to a probability over discrete values.
    Otherwise nll_nats belongs to a density on dequantized data, and bin_width is the
    width of one pixel bin in model coordinates.
    """
    raise NotImplementedError("HINT: Lesson GM1.1. A uniform density on [0, 1) with 256 levels must give exactly 8.")


def active_units(kl, threshold=0.01):
    """Number of latent dimensions whose KL, averaged over images, is at least threshold."""
    raise NotImplementedError("HINT: kl has shape (batch, latent). Average first, then compare.")


def resample_effect(decoder, x, z, z_other):
    """What changes when the code z of each image is replaced by the unrelated code z_other.

    Call the decoder as decoder(z, x); it returns logits. Return two floats:
    1. mean absolute change of the pixel probabilities (0..1);
    2. extra reconstruction NLL in nats per image; positive if z was useful.
    """
    raise NotImplementedError("HINT: two decoder calls with the same x. If both numbers are 0, what does the decoder do with z?")
