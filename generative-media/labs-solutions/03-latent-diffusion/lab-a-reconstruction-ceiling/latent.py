"""The autoencoder contract: sizes, costs, and the latent scale factor (reference)."""
from __future__ import annotations


def latent_shape(height: int, width: int, f: int, c: int) -> tuple[int, int, int]:
    if height % f or width % f:
        raise ValueError(f"{height}x{width} is not divisible by f={f}")
    return height // f, width // f, c


def element_ratio(f: int, c: int) -> float:
    return 3 * f * f / c


def attention_bytes(tokens: int, batch: int, heads: int, bytes_per_element: int) -> int:
    return batch * heads * tokens * tokens * bytes_per_element


def fit_scale_factor(z) -> float:
    return float(1 / z.std())


def to_denoiser(z_raw, scale_factor: float):
    return z_raw * scale_factor


def to_decoder(z_scaled, scale_factor: float):
    return z_scaled / scale_factor
