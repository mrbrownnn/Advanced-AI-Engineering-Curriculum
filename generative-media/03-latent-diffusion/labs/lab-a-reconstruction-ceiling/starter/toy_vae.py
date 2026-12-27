"""Provided. A tiny convolutional autoencoder and synthetic images. Read it; nothing to write.

Shapes follow Stable Diffusion v1: f = 8 and c = 4. Everything else is a toy. The weights in
fixtures/ were trained by fixtures/make_vae.py on the four content types below, in equal
shares. The unit of the raw latent was then set so that its standard deviation is near 5.49
(family_a) and 7.68 (family_b), the values implied by the SD v1 and SDXL scale factors.
Images are torch tensors [N, 3, H, W] in [0, 1]. Raw latents are [N, 4, H/8, W/8].
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

F, C = 8, 4
KINDS = ("photo", "text", "face", "texture")
ROI = 24          # side of the region of interest, in pixels at size 64
WIDTH = 64
torch.set_num_threads(1)


class ToyVAE(nn.Module):
    """Two seeds of this class are two "model families": same shapes, different latent spaces."""

    def __init__(self):
        super().__init__()
        w = WIDTH
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(4), nn.Conv2d(48, w, 3, padding=1), nn.SiLU(),
            nn.Conv2d(w, w, 4, 2, 1), nn.SiLU(), nn.Conv2d(w, 2 * C, 3, padding=1))
        self.decoder = nn.Sequential(
            nn.Conv2d(C, w, 3, padding=1), nn.SiLU(), nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(w, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, 48, 3, padding=1), nn.PixelShuffle(4))

    def encode(self, x):
        """Raw latent (the posterior mean), before any scale factor."""
        return self.encoder(x)[:, :C]

    def decode(self, z):
        """Raw latent to pixels. Not clipped, so gradients flow. Use to_image() to view or score."""
        return self.decoder(z)

    def peaks(self, z) -> list[tuple[str, float]]:
        """(layer name, largest absolute activation) for each decoder layer, in the dtype of z."""
        out = []
        for i, layer in enumerate(self.decoder):
            z = layer(z)
            out.append((f"{i}:{type(layer).__name__}", float(z.abs().max())))
        return out

    def with_gain(self, k: float) -> "ToyVAE":
        """A copy whose second-to-last convolution output is k times larger and whose last
        convolution undoes it. In exact arithmetic it computes the same function."""
        other = ToyVAE()
        other.load_state_dict(self.state_dict())
        first, last = [m for m in other.decoder if isinstance(m, nn.Conv2d)][-2:]
        with torch.no_grad():
            first.weight.mul_(k), first.bias.mul_(k)
            last.weight.div_(k)
        return other.requires_grad_(False)


def load(name: str = "family_a") -> ToyVAE:
    """name is "family_a" or "family_b"."""
    lab = pathlib.Path(__file__).resolve().parent
    if lab.name == "starter":
        lab = lab.parent
    else:                          # the reference lives in <track>/labs-solutions/<module>/<lab>/
        lab = lab.parents[2] / lab.parent.name / "labs" / lab.name
    vae = ToyVAE()
    with np.load(lab / "fixtures" / f"{name}.npz") as data:
        vae.load_state_dict({k: torch.tensor(data[k].astype(np.float32)) for k in data.files})
    return vae.requires_grad_(False)


def to_image(x):
    """What a viewer would get: non-finite values become black, the rest is clipped to [0, 1]."""
    return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)


# ---------------------------------------------------------------- synthetic images

def _photo(rng, n):
    """Smooth background with three soft ellipses. Defined on [0, 1]^2, so n sets only the sampling."""
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    img = rng.uniform(0.2, 0.8, 3)[:, None, None] + rng.uniform(-0.3, 0.3, 3)[:, None, None] * (x - 0.5) \
        + rng.uniform(-0.3, 0.3, 3)[:, None, None] * (y - 0.5)
    for _ in range(3):
        cx, cy = rng.uniform(0, 1, 2)
        rx, ry = rng.uniform(0.1, 0.3, 2)
        d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
        soft = 1 / (1 + np.exp((d - 1) * 12))
        img = img * (1 - soft) + rng.uniform(0.1, 0.9, 3)[:, None, None] * soft
    return img


def _roi(kind, rng, bg):
    """A 24 x 24 patch with the detail that matters, drawn over the 24 x 24 background crop."""
    img = bg.copy()
    ink = rng.uniform(0, 0.25, 3) if bg.mean() > 0.5 else rng.uniform(0.75, 1, 3)
    if kind == "text":                      # three lines of random glyphs, 3 x 5 pixels each
        for line in range(3):
            for col in range(5):
                glyph = rng.random((5, 3)) < 0.55
                top, left = 2 + line * 7, 2 + col * 4
                img[:, top:top + 5, left:left + 3][:, glyph] = ink[:, None]
    elif kind == "face":                    # an oval, two eyes, a mouth
        y, x = np.mgrid[0:ROI, 0:ROI] + 0.5
        cx, cy = rng.uniform(10, 14, 2)
        skin = np.array([0.85, 0.65, 0.5]) * rng.uniform(0.5, 1.1)
        img[:, ((x - cx) / 7) ** 2 + ((y - cy) / 9) ** 2 < 1] = skin[:, None]
        ex, ey = int(cx), int(cy)
        for dx in (-4, 2):
            img[:, ey - 3:ey - 1, ex + dx:ex + dx + 2] = 0.08
        img[:, ey + 4, ex - 3:ex + 3] = np.array([0.6, 0.15, 0.15])[:, None]
    elif kind == "texture":                 # a weave with a period of 2 to 4 pixels
        y, x = np.mgrid[0:ROI, 0:ROI]
        k = 2 * np.pi / rng.uniform(2, 4, 2)
        wave = np.sin(k[0] * x + rng.uniform(0, 6)) * np.sin(k[1] * y + rng.uniform(0, 6))
        img = img + 0.25 * wave
    return img


def images(kind: str, count: int, seed: int, scale: int = 1):
    """Return (x, boxes). x is [count, 3, 64*scale, 64*scale]. boxes[i] = (top, left, side) in pixels.

    scale=2 draws the same scenes at twice the resolution, so a 1-pixel stroke becomes 2 pixels.
    For "photo" the box is an ordinary region of the same size.
    """
    xs, boxes = [], []
    for i in range(count):
        rng = np.random.default_rng((seed, KINDS.index(kind), i))
        top, left = (int(v) for v in rng.integers(0, 64 - ROI + 1, 2))
        state = rng.bit_generator.state
        small = _photo(rng, 64)
        rng.bit_generator.state = state
        big = _photo(rng, 64 * scale)
        patch = _roi(kind, rng, small[:, top:top + ROI, left:left + ROI])
        if kind != "photo":
            t, l, s = top * scale, left * scale, ROI * scale
            big[:, t:t + s, l:l + s] = patch.repeat(scale, 1).repeat(scale, 2)
        xs.append(np.clip(big, 0, 1))
        boxes.append((top * scale, left * scale, ROI * scale))
    return torch.tensor(np.stack(xs), dtype=torch.float32), boxes
