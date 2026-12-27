"""The autoencoder contract: sizes, costs, and the latent scale factor. You write this file."""
from __future__ import annotations


def latent_shape(height: int, width: int, f: int, c: int) -> tuple[int, int, int]:
    """(h, w, c) of the latent of a height x width RGB image.

    Raise ValueError when f does not divide both sides. Do not round.
    """
    raise NotImplementedError("HINT: f applies to each side separately.")


def element_ratio(f: int, c: int) -> float:
    """Image elements per latent element (rho in Lesson GM3.1). Not the ratio of positions."""
    raise NotImplementedError("HINT: an RGB image has 3 channels and the latent has c.")


def attention_bytes(tokens: int, batch: int, heads: int, bytes_per_element: int) -> int:
    """Bytes of one self-attention layer's score matrices if they are all stored (Lesson GM3.2)."""
    raise NotImplementedError("HINT: every token scores against every token, in every head and batch row.")


def fit_scale_factor(z) -> float:
    """One constant that gives the raw latents z (a whole tensor) unit standard deviation."""
    raise NotImplementedError("HINT: Lesson GM3.1, `scale_by_std`.")


def to_denoiser(z_raw, scale_factor: float):
    """Raw encoder output to the space in which the denoiser works."""
    raise NotImplementedError("HINT: which side should have unit variance?")


def to_decoder(z_scaled, scale_factor: float):
    """Exact inverse of to_denoiser."""
    raise NotImplementedError("HINT: SD v1 raw latents have a standard deviation near 5.49.")
