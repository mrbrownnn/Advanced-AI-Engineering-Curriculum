"""The three geometry policies of Lesson 1.2 as array operations. Provided; not part of any exercise.

crop    short side -> S, then keep the middle S x S            (CLIP style)
squash  both sides -> S                                       (SigLIP style)
pad     paste on a square canvas of one colour, then -> S     (LLaVA-1.5 style)
"""
from __future__ import annotations

import numpy as np

from resample import resize

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HALF = (0.5, 0.5, 0.5)
CLIP_FILL = tuple(int(255 * m) for m in CLIP_MEAN)


def apply_policy(rgb: np.ndarray, policy: str, size: int, backend: str = "pil8",
                 fill=CLIP_FILL, crop_shift: int = 0) -> np.ndarray:
    """(H, W, 3) uint8 -> (size, size, 3) uint8. crop_shift moves the crop window, in output pixels."""
    h, w = rgb.shape[:2]
    if policy == "squash":
        return resize(rgb, size, size, backend)
    if policy == "pad":
        side = max(h, w)
        canvas = np.empty((side, side, 3), np.uint8)
        canvas[:] = np.asarray(fill, np.uint8)
        top, left = (side - h) // 2, (side - w) // 2
        canvas[top:top + h, left:left + w] = rgb
        return resize(canvas, size, size, backend)
    if policy == "crop":
        short = min(h, w)
        nh, nw = int(size * h / short), int(size * w / short)
        out = resize(rgb, nh, nw, backend)
        top, left = round((nh - size) / 2), round((nw - size) / 2)
        if nh > nw:
            top = min(max(top + crop_shift, 0), nh - size)
        else:
            left = min(max(left + crop_shift, 0), nw - size)
        return out[top:top + size, left:left + size]
    raise ValueError(f"unknown policy {policy!r}")
