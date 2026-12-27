"""Latent grid <-> tokens (Lesson GM4.1)."""
from __future__ import annotations

import torch


def num_tokens(latent: int, p: int) -> int:
    """Tokens for a square latent of side `latent` cut into p x p patches.

    Raise ValueError if p does not divide the side.
    """
    raise NotImplementedError("HINT: patches per side, squared; reject a side that does not divide.")


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, N, p*p*C). H and W may differ; raise ValueError if p divides either one unevenly.

    Tokens are ordered row by row over the patch grid. Inside a token the order is
    (row in patch, column in patch, channel), so the channel index changes fastest.
    """
    raise NotImplementedError("HINT: split each spatial axis into (patch index, offset inside the patch), then move the axes before you flatten.")


def unpatchify(tokens: torch.Tensor, p: int, height: int, width: int) -> torch.Tensor:
    """Inverse of patchify: (B, N, p*p*C) -> (B, C, height, width). C is read from the last axis."""
    raise NotImplementedError("HINT: undo the steps of patchify in reverse order.")
