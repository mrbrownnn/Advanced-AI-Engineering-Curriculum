"""Text lines, bars, and a small text-presence probe. Provided; not part of any exercise.

A "text line" is a row of random 5 x 7 bitmaps. Its negative is a flat bar of the same size and the same average ink.
Only fine detail separates the two. The probe is one patch projection (P = 14) and a small MLP. It takes the
maximum over patches, so it says "there is text somewhere".

    python text_probe.py        # retrains the probe and rewrites text_probe.npz, about a minute
"""
import pathlib
import sys

import numpy as np
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "_shared"))
from geometry_ops import CLIP_FILL  # noqa: E402
from resample import resize  # noqa: E402

PATCH = 14
torch.set_num_threads(1)
GLYPHS = np.random.default_rng(40).random((24, 7, 5)) < 0.5


def line(rng, height: int, chars: int) -> np.ndarray:
    """(height, about 0.86 * height * chars) ink mask in {0, 1}: 5 columns per glyph and 1 of space."""
    rows = np.concatenate([np.pad(GLYPHS[k], ((0, 0), (0, 1))) for k in rng.integers(0, len(GLYPHS), chars)], 1)
    width = round(height * rows.shape[1] / 7)
    return rows[np.arange(height) * 7 // height][:, np.arange(width) * rows.shape[1] // width].astype(float)


def stamp(img, ink, top, left, colour, text=True):
    """Draw a line, or its flat bar, on an (H, W, 3) uint8 image. Returns a new image."""
    out = img.copy()
    a = ink if text else np.full_like(ink, ink.mean())
    box = out[top:top + ink.shape[0], left:left + ink.shape[1]]
    box[:] = np.round(box + a[: box.shape[0], : box.shape[1], None] * (np.asarray(colour, float) - box))
    return out


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 48, PATCH, PATCH)
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, images):
        """(B, H, W, 3) uint8 -> (B,) logits. Above 0 means "text"."""
        x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 127.5 - 1
        return self.mlp(self.conv(x).flatten(2).transpose(1, 2))[..., 0].amax(1)


def load_probe() -> Probe:
    p = Probe()
    with np.load(HERE / "text_probe.npz") as z:
        p.load_state_dict({k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files})
    return p.eval().requires_grad_(False)


def training_window(rng, text):
    """A 112 px encoder window with a line 1.5-20 px high after an antialiased resize. Half have a fill border."""
    target = rng.uniform(1.5, 20)
    side = int(112 * 28 / target)
    bg, fg = rng.uniform(120, 255, 3), rng.uniform(0, 90, 3)
    if rng.random() < .3:
        bg, fg = fg, bg
    img = np.full((side, side, 3), np.round(bg), np.uint8)
    edge = int(rng.uniform(0, .3) * side) if rng.random() < .5 else 0
    left = edge + int(rng.integers(0, max(side // 4, 1)))
    ink = line(rng, 28, 60)[:, : int(rng.uniform(.3, 1) * (side - left))]
    img = stamp(img, ink, int(rng.integers(0, side - 28)), left, fg, text)
    img[:, :edge] = CLIP_FILL
    return resize(img[:, ::rng.choice((-1, 1))], 112, 112, "torch")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = np.arange(7000) % 2
    x = np.stack([training_window(rng, t) for t in y])
    torch.manual_seed(0)
    model = Probe()
    opt = torch.optim.AdamW(model.parameters(), 2e-3)
    for step in range(2500):
        i = torch.randint(6000, (64,)).numpy()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[i]), torch.from_numpy(y[i]).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        ok = (model(x[6000:]).numpy() > 0) == y[6000:]
    print("held-out accuracy on 1.5-20 px lines:", ok.mean())
    np.savez_compressed(HERE / "text_probe.npz", **{k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()})
