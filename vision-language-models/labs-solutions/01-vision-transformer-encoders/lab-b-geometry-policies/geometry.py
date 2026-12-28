"""Geometry arithmetic (Lesson 1.2): what crop, pad and squash keep, shrink and distort."""
from __future__ import annotations


def scales(h, w, size, policy):
    if policy == "crop":
        s = size / min(h, w)
        return s, s
    if policy == "pad":
        s = size / max(h, w)
        return s, s
    if policy == "squash":
        return size / h, size / w
    raise ValueError(f"unknown policy {policy!r}")


def kept_fraction(h, w, policy):
    return min(h, w) / max(h, w) if policy == "crop" else 1.0


def kept_box(h, w, policy):
    if policy != "crop":
        return 0.0, float(h), 0.0, float(w)
    side = min(h, w)
    top, left = (h - side) / 2, (w - side) / 2
    return top, top + side, left, left + side


def content_box(h, w, size, policy):
    if policy != "pad":
        return 0.0, float(size), 0.0, float(size)
    s = size / max(h, w)
    top, left = (size - h * s) / 2, (size - w * s) / 2
    return top, size - top, left, size - left


def to_encoder(y, x, h, w, size, policy):
    sy, sx = scales(h, w, size, policy)
    top, _, left, _ = kept_box(h, w, policy)
    pad_top, _, pad_left, _ = content_box(h, w, size, policy)
    return (y - top) * sy + pad_top, (x - left) * sx + pad_left


def glyph_in_patches(glyph, h, w, size, patch, policy):
    return glyph * scales(h, w, size, policy)[0] / patch


def distortion(h, w, policy):
    sy, sx = scales(h, w, 1, policy)
    return max(sy, sx) / min(sy, sx)


def alias_period(period, factor):
    f = factor / period
    f = abs(f - round(f))
    return 1 / f if f > 1e-9 else float("inf")
