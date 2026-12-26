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
    _check_sides(height, width)
    per_side = cfg["crop"] // cfg["patch"]
    patches = per_side * per_side
    positions = patches + cfg["extra_tokens"] - (1 if cfg["strategy"] == "default" else 0)
    return {"positions": positions, "crops": 1, "encoder_patches": patches}


def _check_sides(height: int, width: int) -> None:
    if height < 1 or width < 1:
        raise ValueError("image sides must be at least 1 pixel")


def select_best_resolution(height: int, width: int, grids: list) -> tuple[int, int]:
    """Pick the (grid_h, grid_w) that keeps the most original pixels.

    For each grid: fit the image inside it keeping aspect ratio (sides truncated to int).
    Effective pixels = min(fitted area, original area). Prefer more effective pixels,
    then less wasted grid area (grid area - effective); on a full tie keep the first grid.
    """
    best, best_eff, best_waste = None, -1, None
    for gh, gw in grids:
        scale = min(gw / width, gh / height)
        eff = min(int(width * scale) * int(height * scale), width * height)
        waste = gh * gw - eff
        if eff > best_eff or (eff == best_eff and waste < best_waste):
            best, best_eff, best_waste = (gh, gw), eff, waste
    return best


def llava_next_breakdown(height: int, width: int, cfg: dict) -> dict:
    """LLaVA-NeXT AnyRes: base image plus tiles, padding removed, one newline per row.

    Returns {"positions", "grid", "crops", "unpadded", "newlines", "base",
    "encoder_patches"}. grid is (h, w); crops counts tiles plus the base image;
    base includes the extra (CLS) tokens before the strategy subtraction.
    Padding rows/columns are removed symmetrically: (grid - content) // 2 from each side,
    content = int(round(other_side * scale, 7)).
    """
    _check_sides(height, width)
    crop, patch = cfg["crop"], cfg["patch"]
    gh, gw = select_best_resolution(height, width, cfg["grid_pinpoints"])
    rows, cols = gh // patch, gw // patch
    if width / height > cols / rows:
        content = int(round(height * (cols / width), 7))
        rows -= ((rows - content) // 2) * 2
    else:
        content = int(round(width * (rows / height), 7))
        cols -= ((cols - content) // 2) * 2
    unpadded = rows * cols
    newlines = rows
    base_patches = (crop // patch) ** 2
    base = base_patches + cfg["extra_tokens"]
    crops = (gh // crop) * (gw // crop) + 1
    positions = unpadded + newlines + base - (1 if cfg["strategy"] == "default" else 0)
    return {"positions": positions, "grid": (gh, gw), "crops": crops, "unpadded": unpadded,
            "newlines": newlines, "base": base, "encoder_patches": crops * base_patches}


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL resize: both sides become multiples of factor, area kept within the bounds.

    Round each side to the nearest multiple of factor. If the area is above max_pixels,
    divide the ORIGINAL sides by beta = sqrt(h*w/max_pixels) and round DOWN. If it is
    below min_pixels, multiply by sqrt(min_pixels/(h*w)) and round UP.
    Raises ValueError if the aspect ratio is above 200 (200 itself is allowed).
    """
    _check_sides(height, width)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio above 200 is rejected")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def qwen2vl_breakdown(height: int, width: int, cfg: dict) -> dict:
    """Qwen2-VL: smart_resize, patchify, merge merge x merge patches into one position.

    Returns {"positions", "resized", "encoder_patches", "crops"} (crops is 1).
    """
    patch, merge = cfg["patch"], cfg["merge"]
    h, w = smart_resize(height, width, patch * merge, cfg["min_pixels"], cfg["max_pixels"])
    patches = (h // patch) * (w // patch)
    return {"positions": patches // (merge * merge), "resized": (h, w),
            "encoder_patches": patches, "crops": 1}


def blip2_positions(height: int, width: int, cfg: dict) -> dict:
    """BLIP-2: a fixed number of learned queries for any input size.

    Returns {"positions", "crops", "encoder_patches"}; encoder_patches is None because
    the README gives no encoder input size for this pipeline.
    """
    _check_sides(height, width)
    return {"positions": cfg["num_query_tokens"], "crops": 1, "encoder_patches": None}


def account(height: int, width: int, cfg: dict) -> dict:
    """Dispatch on cfg["arch"] ("llava", "llava_next", "qwen2vl", "blip2")."""
    fn = {"llava": llava_positions, "llava_next": llava_next_breakdown,
          "qwen2vl": qwen2vl_breakdown, "blip2": blip2_positions}[cfg["arch"]]
    return fn(height, width, cfg)


def whisper_frontend(seconds: float) -> dict:
    """Pinned Whisper contract: 16 kHz, 10 ms hop, pad or truncate to 30 s, 2 frames per position.

    Returns {"samples", "mel_frames", "encoder_positions" (what the encoder runs on),
    "real_positions" (positions backed by real audio), "eta" (real / encoder),
    "dropped_s" (audio cut off), "chunks" (30 s windows needed to keep all audio,
    at least 1)}. Raises ValueError for a negative duration.
    """
    if seconds < 0:
        raise ValueError("duration must be >= 0")
    window, rate, hop, per_position = 30.0, 16_000, 0.010, 2
    frames = round(window / hop)
    positions = frames // per_position
    real = round(min(seconds, window) / hop) // per_position
    return {"samples": int(window * rate), "mel_frames": frames, "encoder_positions": positions,
            "real_positions": real, "eta": real / positions,
            "dropped_s": max(0.0, seconds - window), "chunks": max(1, math.ceil(seconds / window))}


def logical_kv_bytes(positions: int, decoder: dict) -> int:
    """Logical decoder KV bytes: positions x 2 (K,V) x layers x kv_heads x head_dim x elem_bytes."""
    per_position = 2 * decoder["layers"] * decoder["kv_heads"] * decoder["head_dim"] * decoder["elem_bytes"]
    return positions * per_position
