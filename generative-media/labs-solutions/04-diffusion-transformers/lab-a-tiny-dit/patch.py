"""Latent grid <-> tokens (Lesson GM4.1)."""
from __future__ import annotations

import torch


def num_tokens(latent: int, p: int) -> int:
    """Tokens for a square latent of side `latent` cut into p x p patches.

    Raise ValueError if p does not divide the side.
    """
    if p < 1 or latent % p:
        raise ValueError(f"patch size {p} does not divide latent side {latent}")
    return (latent // p) ** 2


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, N, p*p*C). H and W may differ; raise ValueError if p divides either one unevenly.

    Tokens are ordered row by row over the patch grid. Inside a token the order is
    (row in patch, column in patch, channel), so the channel index changes fastest.
    """
    B, C, H, W = x.shape
    if p < 1 or H % p or W % p:
        raise ValueError(f"patch size {p} does not divide {H} x {W}")
    x = x.reshape(B, C, H // p, p, W // p, p)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)


def unpatchify(tokens: torch.Tensor, p: int, height: int, width: int) -> torch.Tensor:
    """Inverse of patchify: (B, N, p*p*C) -> (B, C, height, width). C is read from the last axis."""
    B, _, values = tokens.shape
    C = values // (p * p)
    x = tokens.reshape(B, height // p, width // p, p, p, C)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(B, C, height, width)
