"""The pixel contract (Lesson 1.1): from decoded pixels to the numbers an encoder was trained on.

You write the bodies. Images are (H, W, C) uint8 arrays. Encoder inputs are (3, H, W) float32.
"""
from __future__ import annotations

import numpy as np  # noqa: F401

from geometry_ops import apply_policy  # noqa: F401  (provided: crop, squash, pad)

WHITE = (255, 255, 255)


def exif_transpose(pixels, tag):
    """The upright image for EXIF orientation `tag` (1-8). Any other tag: return the pixels unchanged.

    The tag names the visual side of the STORED row 0 and column 0:
    1 top/left, 2 top/right, 3 bottom/right, 4 bottom/left, 5 left/top, 6 right/top, 7 right/bottom, 8 left/bottom.
    """
    raise NotImplementedError("HINT: four of the eight tags swap height and width. The others only flip.")


def flatten_alpha(pixels, trns=None, background=WHITE):
    """(H, W, 3) uint8 without transparency.

    C = 1: gray, repeated over three channels. C = 3: colour. C = 4: the last channel is alpha, 0-255.
    trns: a colour with C entries. Pixels equal to it in every channel are fully transparent.
    Transparent parts show `background`. Partial alpha blends linearly. Round to the nearest level.
    """
    raise NotImplementedError("HINT: the mode does not tell you whether a tRNS colour exists. Blend in float.")


def load_rgb(upload, background=WHITE):
    """Upright, opaque (H, W, 3) uint8 pixels of a scenes.Upload."""
    raise NotImplementedError("HINT: two steps you already have. Read all the metadata of the upload.")


def normalize(rgb, mean, std):
    """(H, W, 3) uint8 -> (3, H, W) float32: rescale by 1/255, then subtract the mean and divide by std."""
    raise NotImplementedError("HINT: Lesson 1.1, steps 1 and 2. Then move the channels to the front.")


def preprocess(upload, cfg, backend="pil8"):
    """The whole pipeline. `cfg` is a tiny_vit.Config: use policy, size, mean and std."""
    raise NotImplementedError("HINT: load, geometry, normalize. The geometry step is provided.")


def allowed_range(mean, std):
    """(low, high), three values each: the normalized values of pixel 0 and pixel 255."""
    raise NotImplementedError("HINT: Lesson 1.1, range check. No correct input leaves this range.")


def channel_stats(x):
    """(means, stds), three values each, of a (3, H, W) tensor."""
    raise NotImplementedError("HINT: average over the two spatial axes only.")


def tensor_diff(cand, gold):
    """(delta_max, rho): the largest absolute difference and the fraction of elements that differ."""
    raise NotImplementedError("HINT: Lesson 1.7. Both are plain floats.")
