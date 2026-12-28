"""Synthetic images. Provided; not part of any exercise. No photographs and no files.

A scene is one coloured shape on a soft striped background. It can be drawn at any size, so the same
content exists at every resolution. An Upload is what a decoder would hand you: stored pixels plus
the metadata that says how to read them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("disc", "square", "triangle", "cross")
COLOURS = {"red": (215, 45, 40), "green": (40, 170, 70), "blue": (45, 80, 215), "yellow": (230, 205, 50)}


@dataclass(frozen=True)
class Scene:
    shape: int          # index into SHAPES
    colour: int         # index into COLOURS
    cx: float           # centre, as a fraction of the width
    cy: float
    radius: float       # as a fraction of the short side
    top: tuple          # background colour at the top, 0-255
    bottom: tuple
    stripe: tuple       # (cycles across x, cycles across y, phase, amplitude)

    @property
    def cell(self) -> int:
        """Which cell of a 3 x 3 layout holds the centre, in reading order."""
        return 3 * min(int(3 * self.cy), 2) + min(int(3 * self.cx), 2)

    @property
    def labels(self) -> tuple:
        return self.shape, self.colour, self.cell


def random_scene(rng) -> Scene:
    base = rng.uniform(60, 200)
    return Scene(int(rng.integers(4)), int(rng.integers(4)), float(rng.uniform(.18, .82)),
                 float(rng.uniform(.18, .82)), float(rng.uniform(.13, .22)),
                 tuple(np.clip(base + rng.uniform(-35, 35, 3), 0, 255)),
                 tuple(np.clip(base + rng.uniform(-35, 35, 3), 0, 255)),
                 (float(rng.uniform(0, 4)), float(rng.uniform(0, 4)), float(rng.uniform(0, 6.28)),
                  float(rng.uniform(0, 14))))


def draw(scene: Scene, height: int, width: int | None = None, noise: float = 0.0, seed: int = 0):
    """(rgb uint8, coverage in [0, 1]). Coverage is 1 inside the shape and soft at its edge."""
    width = width or height
    short = min(height, width)
    y, x = np.mgrid[:height, :width] + 0.5
    v, u = y / height, x / width
    dx, dy = (x - scene.cx * width) / short, (y - scene.cy * height) / short
    r = scene.radius
    dist = {0: np.hypot(dx, dy) - r,
            1: np.maximum(abs(dx), abs(dy)) - 0.88 * r,
            2: np.maximum(0.87 * abs(dx) + 0.5 * -dy - 0.6 * r, dy - 0.75 * r),
            3: np.maximum(np.minimum(abs(dx), abs(dy)) - 0.3 * r, np.maximum(abs(dx), abs(dy)) - r)}[scene.shape]
    cover = np.clip(0.5 - dist * short, 0, 1)[..., None]
    kx, ky, phase, amp = scene.stripe
    bg = (1 - v)[..., None] * scene.top + v[..., None] * scene.bottom
    bg = bg + (amp * np.sin(2 * np.pi * (kx * u + ky * v) + phase))[..., None]
    img = (1 - cover) * bg + cover * np.asarray(list(COLOURS.values())[scene.colour], float)
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8), cover[..., 0]


@dataclass
class Upload:
    """Decoded but not yet interpreted. `pixels` is (H, W, C) uint8 with C = 1, 3 or 4."""
    name: str
    kind: str
    pixels: np.ndarray
    mode: str                       # "L", "RGB" or "RGBA"
    orientation: int = 1            # EXIF tag 274: how the STORED pixels must be transposed
    trns: tuple | None = None       # the colour a tRNS chunk marks as fully transparent; mode stays "RGB"
    scene: Scene | None = None


def store_rotated(upright: np.ndarray, tag: int) -> np.ndarray:
    """Pixels as a phone held sideways stores them. Tag 6: turn them 90 degrees clockwise to view."""
    return {1: upright, 3: upright[::-1, ::-1], 6: np.rot90(upright, 1), 8: np.rot90(upright, -1)}[tag].copy()


def photo(rng, h, w, name, tag=1, noise=4.0) -> Upload:
    s = random_scene(rng)
    img, _ = draw(s, h, w, noise, int(rng.integers(1 << 30)))
    return Upload(name, "photo" if tag == 1 else "EXIF photo", store_rotated(img, tag), "RGB", tag, None, s)


def gray_scan(rng, h, w, name) -> Upload:
    s = random_scene(rng)
    img, _ = draw(s, h, w, 3.0, int(rng.integers(1 << 30)))
    return Upload(name, "gray scan", np.round(img.mean(-1, keepdims=True)).astype(np.uint8), "L", scene=s)


def logo(rng, h, w, name, how) -> Upload:
    """A shape on a transparent background whose hidden colour is black. how: "RGBA" or "tRNS"."""
    s = random_scene(rng)
    img, cover = draw(s, h, w)
    if how == "RGBA":
        rgb = np.where(cover[..., None] > 0, img, 0)
        return Upload(name, "RGBA logo", np.dstack([rgb, np.round(255 * cover)]).astype(np.uint8), "RGBA", scene=s)
    return Upload(name, "tRNS logo", np.where(cover[..., None] >= .5, img, 0).astype(np.uint8), "RGB",
                  trns=(0, 0, 0), scene=s)


def upload_set(seed: int = 0, per_kind: int = 4) -> list[Upload]:
    """Photos (upright and EXIF-rotated), gray scans, RGBA and tRNS logos, and odd sizes."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(per_kind):
        out += [photo(rng, 150, 200, f"photo-{i}"),
                photo(rng, 200, 150, f"exif-{i}", tag=(6, 8, 3, 6)[i % 4]),
                gray_scan(rng, 180, 140, f"scan-{i}"),
                logo(rng, 160, 160, f"rgba-{i}", "RGBA"),
                logo(rng, 160, 160, f"trns-{i}", "tRNS"),
                photo(rng, 113, 171, f"odd-{i}")]
    return out
