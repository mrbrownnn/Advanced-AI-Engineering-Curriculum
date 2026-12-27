"""Measurements that locate a reconstruction failure. You write this file.

Images are [N, 3, H, W] with values in [0, 1]. A box is (top, left, side) in pixels.
"""
from __future__ import annotations


def psnr(x, y, box=None) -> float:
    """Peak signal-to-noise ratio in dB with peak 1, over all elements of x and y.

    With a box, use only the pixels inside it. Identical inputs give math.inf.
    """
    raise NotImplementedError("HINT: crop first, then take the mean squared error.")


def optimize_latent(decode, target, z0, boxes, steps: int = 200, lr: float = 0.2):
    """Search for latents whose decoding matches `target` inside each image's box.

    decode  differentiable function, latents to pixels; do not change its weights
    z0      starting raw latents [N, C, h, w]; must not be modified
    boxes   one box per image; pixels outside the box do not count
    Use Adam with learning rate lr on the latents. Images must not affect each other.
    Return, for each image separately, the best latent seen, with z0 itself as a candidate,
    so the result is never worse than z0. The returned tensor carries no gradient.
    """
    raise NotImplementedError("HINT: the latent is the parameter. The last step is not always the best one.")


def diagnose(round_trip_db: float, best_db: float, need_db: float) -> str:
    """Name the limit for one crop that needs at least need_db to be usable.

    "ok"                       the round trip is already good enough
    "encoder loss"             it is not, but an optimized latent is
    "decoder range suspected"  neither is; a failed search is evidence, not proof
    """
    raise NotImplementedError("HINT: Lesson GM3.1 separates two limits. Which measurement sees which?")


def decode_tiled(decode, z, tile: int, overlap: int, f: int):
    """Decode z in square tiles and blend them.

    tile, overlap  in latent positions, 0 <= overlap < tile (else ValueError)
    f              pixels per latent position
    decode() must never receive a side longer than `tile`. Tiles advance by tile - overlap,
    and the last tile in a row or column ends at the border. Where tiles overlap, take a
    weighted mean whose weights fall towards each tile's own edges. If tile covers all of z,
    the result equals decode(z).
    """
    raise NotImplementedError("HINT: accumulate weighted pixels and weights, then divide.")


def overflow_layers(peaks, limit: float = 65504.0) -> list[str]:
    """Names of layers whose peak does not fit in fp16, in order.

    peaks  [(name, largest absolute activation)] from ToyVAE.peaks, measured in fp32.
           A peak may already be inf or nan; that layer counts too.
    """
    raise NotImplementedError("HINT: how does nan compare with a number?")
