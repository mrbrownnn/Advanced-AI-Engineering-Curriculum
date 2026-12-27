"""The latent codec of an image service. Uses your functions from latent.py.

The scale factor is taken from data, like `scale_by_std` in latent-diffusion, so the codec
works with any autoencoder and needs no configuration.
"""
from __future__ import annotations

from latent import fit_scale_factor, to_decoder, to_denoiser


class LatentCodec:
    def __init__(self, vae):
        self.vae = vae
        self.scale_factor = None
        self.stats = {"encoded": 0, "decoded": 0, "last_latent_std": None}

    def encode(self, x):
        """Images to latents scaled by the stored constant, ready for the denoiser."""
        raw = self.vae.encode(x)
        if self.scale_factor is None:      # first batch only: afterwards it is part of the contract
            self.scale_factor = fit_scale_factor(raw)
        z = to_denoiser(raw, self.scale_factor)
        self.stats["encoded"] += len(x)
        self.stats["last_latent_std"] = float(z.std())
        return z

    def decode(self, z):
        """Denoiser latents to images."""
        if self.scale_factor is None:
            raise RuntimeError("no scale factor yet: encode a batch first")
        self.stats["decoded"] += len(z)
        return self.vae.decode(to_decoder(z, self.scale_factor))
