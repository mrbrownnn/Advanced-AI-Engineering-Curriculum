"""A tiny dual encoder trained on toy_world. Not part of any exercise.

    model = load("a")                      # or "b": same recipe, other seed
    x = preprocess(raw_uint8_images)       # the checkpoint's own transform
    u = model.image(x)                     # raw features, NOT normalized
    t = model.text(["a photo of a ring"])  # raw features, NOT normalized

These checkpoints have about 94k weights and have only seen drawn shapes. No number made with them
is a result about CLIP, SigLIP or any other real model.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

from toy_world import VOCAB, tokenize

HERE = pathlib.Path(__file__).resolve().parent
MEAN, STD = np.float32([0.33, 0.33, 0.33]), np.float32([0.18, 0.17, 0.18])
DIM = 48
torch.set_num_threads(1)


def half(raw):
    """2 x 2 area average: (n, 48, 64, 3) uint8 -> (n, 24, 32, 3) float32 in [0, 1]."""
    x = np.asarray(raw, np.float32) / 255
    return (x[:, ::2, ::2] + x[:, 1::2, ::2] + x[:, ::2, 1::2] + x[:, 1::2, 1::2]) / 4


def preprocess(raw) -> np.ndarray:
    """The checkpoint's transform: halve, crop the centre 24 x 24, normalize. Returns (n, 3, 24, 24)."""
    return ((half(raw)[:, :, 4:28] - MEAN) / STD).transpose(0, 3, 1, 2)


class DualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(32 * 36, DIM))
        self.embed = nn.Embedding(len(VOCAB), 32)
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.proj = nn.Linear(64, DIM)
        self.log_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def encode_image(self, x):
        return self.conv(x)

    def encode_text(self, ids):
        h, _ = self.gru(self.embed(ids))
        last = (ids != 0).sum(1).clamp(min=1) - 1
        return self.proj(h[torch.arange(len(ids)), last])

    @property
    def scale(self) -> float:
        return float(self.log_scale.detach().exp())

    @torch.no_grad()
    def image(self, x, batch=500) -> np.ndarray:
        x = torch.as_tensor(np.asarray(x, np.float32))
        return torch.cat([self.encode_image(b) for b in x.split(batch)]).numpy().astype(np.float64)

    @torch.no_grad()
    def text(self, texts, batch=2000) -> np.ndarray:
        ids = torch.as_tensor(tokenize(list(texts)))
        return torch.cat([self.encode_text(b) for b in ids.split(batch)]).numpy().astype(np.float64)


def load(name: str = "a") -> DualEncoder:
    model = DualEncoder()
    with np.load(HERE / f"toy_clip_{name}.npz") as f:
        model.load_state_dict({k: torch.tensor(f[k].astype(np.float32)) for k in f.files})
    return model.eval()


def unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)
