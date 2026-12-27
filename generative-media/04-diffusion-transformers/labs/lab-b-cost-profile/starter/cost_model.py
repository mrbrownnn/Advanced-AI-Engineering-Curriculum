"""The DiT cost model of Lesson GM4.3 as functions. You write the TODOs.

One multiply plus one add is 2 FLOPs. N is tokens per image, d the width, L the depth.
The model covers attention and MLP products only. The VAE decode is not included.
"""
from __future__ import annotations


def tokens(pixels: int, factor: int = 8, patch: int = 2) -> int:
    """Tokens of a square image of side `pixels`. Raise ValueError if the grid does not divide evenly."""
    raise NotImplementedError("HINT: one token covers factor x patch pixels on each side.")


def forward_flops(N: int, d: int, L: int) -> int:
    """FLOPs of one denoiser forward pass for one sample."""
    raise NotImplementedError("HINT: a linear term in N and a quadratic term in N, for each block.")


def attention_share(N: int, d: int) -> float:
    """Attention FLOPs as a fraction of ALL block FLOPs, between 0 and 1.

    This is not the attention-to-linear ratio that the lesson prints.
    """
    raise NotImplementedError("HINT: the lesson gives attention / linear. A share divides by the sum.")


def tokens_at_share(share: float, d: int) -> float:
    """The token count at which attention_share equals `share`, for 0 <= share < 1."""
    raise NotImplementedError("HINT: solve attention_share(N, d) = share for N.")


def image_flops(N: int, d: int, L: int, steps: int, guided: bool) -> int:
    """Denoiser FLOPs for one image. `guided` means classifier-free guidance."""
    raise NotImplementedError("HINT: Lesson GM4.3, three cost levels.")


def score_bytes(N: int, heads: int, samples: int = 1, bytes_per_value: int = 2) -> int:
    """Memory of the attention scores that an unfused kernel stores for one block.

    `samples` counts sequences in the forward call, so a batched guidance pass has two per image.
    """
    raise NotImplementedError("HINT: one N x N table per head, per sequence.")


def max_batch(memory: int, fixed: int, per_image: int) -> int:
    """Largest number of images that fits: `fixed` bytes once, plus `per_image` for each. 0 if none fits."""
    raise NotImplementedError("HINT: subtract what is paid once, then divide. Can the result be negative?")
