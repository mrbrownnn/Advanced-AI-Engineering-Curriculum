"""Token accountant: decoder-visible positions from a processor contract (Lesson 21.2).

All sizes are (height, width) in pixels, in that order, as the processors use them.
A "config" is one entry of fixtures/processor_configs.json.
"""
from __future__ import annotations

import math


def llava_positions(height: int, width: int, cfg: dict) -> dict:
    """LLaVA-1.5: resize the shortest edge, center-crop to crop x crop, drop CLS by default.

    Returns {"positions", "crops", "encoder_patches"}. encoder_patches counts image
    patches only (no CLS). The answer does not depend on height/width; both must be >= 1.
    Raises ValueError for a non-positive side.
    """
    raise NotImplementedError("HINT: Count the patches of the crop that reaches the encoder, not of the raw image.")


def _check_sides(height: int, width: int) -> None:
    if height < 1 or width < 1:
        raise ValueError("image sides must be at least 1 pixel")


def select_best_resolution(height: int, width: int, grids: list) -> tuple[int, int]:
    """Pick the (grid_h, grid_w) that keeps the most original pixels.

    For each grid: fit the image inside it keeping aspect ratio (sides truncated to int).
    Effective pixels = min(fitted area, original area). Prefer more effective pixels,
    then less wasted grid area (grid area - effective); on a full tie keep the first grid.
    """
    raise NotImplementedError("HINT: Compare how many original pixels survive fitting into each grid.")


def llava_next_breakdown(height: int, width: int, cfg: dict) -> dict:
    """LLaVA-NeXT AnyRes: base image plus tiles, padding removed, one newline per row.

    Returns {"positions", "grid", "crops", "unpadded", "newlines", "base",
    "encoder_patches"}. grid is (h, w); crops counts tiles plus the base image;
    base includes the extra (CLS) tokens before the strategy subtraction.
    Padding rows/columns are removed symmetrically: (grid - content) // 2 from each side,
    content = int(round(other_side * scale, 7)).
    """
    raise NotImplementedError("HINT: Which feature rows or columns come from padding only? Then add newlines and the base image.")


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL resize: both sides become multiples of factor, area kept within the bounds.

    Round each side to the nearest multiple of factor. If the area is above max_pixels,
    divide the ORIGINAL sides by beta = sqrt(h*w/max_pixels) and round DOWN. If it is
    below min_pixels, multiply by sqrt(min_pixels/(h*w)) and round UP.
    Raises ValueError if the aspect ratio is above 200 (200 itself is allowed).
    """
    raise NotImplementedError("HINT: Round first, then check the area against both bounds.")


def qwen2vl_breakdown(height: int, width: int, cfg: dict) -> dict:
    """Qwen2-VL: smart_resize, patchify, merge merge x merge patches into one position.

    Returns {"positions", "resized", "encoder_patches", "crops"} (crops is 1).
    """
    raise NotImplementedError("HINT: Count patches on the resized image, then apply the 2x2 merge.")


def blip2_positions(height: int, width: int, cfg: dict) -> dict:
    """BLIP-2: a fixed number of learned queries for any input size.

    Returns {"positions", "crops", "encoder_patches"}; encoder_patches is None because
    the README gives no encoder input size for this pipeline.
    """
    raise NotImplementedError("HINT: Does resolution matter after a fixed set of learned queries?")


def account(height: int, width: int, cfg: dict) -> dict:
    """Dispatch on cfg["arch"] ("llava", "llava_next", "qwen2vl", "blip2")."""
    raise NotImplementedError("HINT: One dispatch on cfg['arch'].")


def whisper_frontend(seconds: float) -> dict:
    """Pinned Whisper contract: 16 kHz, 10 ms hop, pad or truncate to 30 s, 2 frames per position.

    Returns {"samples", "mel_frames", "encoder_positions" (what the encoder runs on),
    "real_positions" (positions backed by real audio), "eta" (real / encoder),
    "dropped_s" (audio cut off), "chunks" (30 s windows needed to keep all audio,
    at least 1)}. Raises ValueError for a negative duration.
    """
    raise NotImplementedError("HINT: What input length does the encoder expect, whatever the clip length?")


def logical_kv_bytes(positions: int, decoder: dict) -> int:
    """Logical decoder KV bytes: positions x 2 (K,V) x layers x kv_heads x head_dim x elem_bytes."""
    raise NotImplementedError("HINT: Module 03, Lesson 3.1: K and V, every layer, every KV head.")
