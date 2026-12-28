"""The pixel contract (Lesson 1.1): from decoded pixels to the numbers an encoder was trained on."""
from __future__ import annotations

import numpy as np

from geometry_ops import apply_policy

WHITE = (255, 255, 255)


def exif_transpose(pixels, tag):
    p = np.asarray(pixels)
    if tag not in range(1, 9):
        return p
    if tag in (5, 6, 7, 8):
        p = p.swapaxes(0, 1)
    if tag in (3, 4, 7, 8):
        p = p[::-1]
    if tag in (2, 3, 6, 7):
        p = p[:, ::-1]
    return p


def flatten_alpha(pixels, trns=None, background=WHITE):
    p = np.asarray(pixels)
    rgb = np.repeat(p, 3, axis=2) if p.shape[2] == 1 else p[..., :3]
    if p.shape[2] == 4:
        a = p[..., 3:].astype(np.float64) / 255
    elif trns is not None:
        a = 1.0 - (p == np.asarray(trns)).all(axis=2, keepdims=True)
    else:
        return rgb
    return np.round(a * rgb + (1 - a) * np.asarray(background, np.float64)).astype(np.uint8)


def load_rgb(upload, background=WHITE):
    return flatten_alpha(exif_transpose(upload.pixels, upload.orientation), upload.trns, background)


def normalize(rgb, mean, std):
    x = np.asarray(rgb, np.float32) / np.float32(255)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return x.transpose(2, 0, 1)


def preprocess(upload, cfg, backend="pil8"):
    return normalize(apply_policy(load_rgb(upload), cfg.policy, cfg.size, backend), cfg.mean, cfg.std)


def allowed_range(mean, std):
    mean, std = np.asarray(mean), np.asarray(std)
    return (0 - mean) / std, (1 - mean) / std


def channel_stats(x):
    x = np.asarray(x, np.float64)
    return x.mean(axis=(1, 2)), x.std(axis=(1, 2))


def tensor_diff(cand, gold):
    d = np.abs(np.asarray(cand, np.float64) - np.asarray(gold, np.float64))
    return float(d.max()), float((d > 0).mean())
