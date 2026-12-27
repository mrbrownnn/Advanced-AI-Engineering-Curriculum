"""The DiT cost model of Lesson GM4.3 as functions. You write the TODOs.

One multiply plus one add is 2 FLOPs. N is tokens per image, d the width, L the depth.
The model covers attention and MLP products only. The VAE decode is not included.
"""
from __future__ import annotations


def tokens(pixels: int, factor: int = 8, patch: int = 2) -> int:
    """Tokens of a square image of side `pixels`. Raise ValueError if the grid does not divide evenly."""
    side, rest = divmod(pixels, factor * patch)
    if rest or side < 1:
        raise ValueError(f"{pixels} px is not a multiple of {factor} x {patch}")
    return side * side


def forward_flops(N: int, d: int, L: int) -> int:
    """FLOPs of one denoiser forward pass for one sample."""
    return L * (24 * N * d * d + 4 * N * N * d)


def attention_share(N: int, d: int) -> float:
    """Attention FLOPs as a fraction of ALL block FLOPs, between 0 and 1.

    This is not the attention-to-linear ratio that the lesson prints.
    """
    return N / (N + 6 * d)


def tokens_at_share(share: float, d: int) -> float:
    """The token count at which attention_share equals `share`, for 0 <= share < 1."""
    return 6 * d * share / (1 - share)


def image_flops(N: int, d: int, L: int, steps: int, guided: bool) -> int:
    """Denoiser FLOPs for one image. `guided` means classifier-free guidance."""
    return steps * (2 if guided else 1) * forward_flops(N, d, L)


def score_bytes(N: int, heads: int, samples: int = 1, bytes_per_value: int = 2) -> int:
    """Memory of the attention scores that an unfused kernel stores for one block.

    `samples` counts sequences in the forward call, so a batched guidance pass has two per image.
    """
    return N * N * heads * samples * bytes_per_value


def max_batch(memory: int, fixed: int, per_image: int) -> int:
    """Largest number of images that fits: `fixed` bytes once, plus `per_image` for each. 0 if none fits."""
    return max(0, (memory - fixed) // per_image)
