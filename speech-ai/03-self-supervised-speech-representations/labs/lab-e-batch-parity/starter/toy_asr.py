"""Provided. A tiny tone recognizer: convolution stack, one attention block, one linear layer.

A clip is a sequence of tones from a set of 8, with short silences and noise. The transcript is
the tone sequence. Loudness and recording offset vary by clip. The three checkpoints differ in
the normalization layer and in the input normalization used in training.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from convstack import SAMPLE_RATE, ConvStack

TONES, WIDTH = 8, 16
# name: (normalization layer, input normalization used in training)
CHECKPOINTS = {"toy-group": ("group", True), "toy-layer": ("layer", True), "toy-layer-raw": ("layer", False)}


class ToyASR(nn.Module):
    """model(batch, mask) -> (features, logits). mask: (batch, frames), True for real frames, or None."""

    def __init__(self, norm: str, seed: int = 0):
        super().__init__()
        self.front = ConvStack(channels=WIDTH, norm=norm, seed=seed)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, TONES + 1)       # class 0 is silence

    def forward(self, batch, mask=None):
        h = self.front(batch)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        keep = None if mask is None else mask[:, None, :].expand(-1, h.shape[1], -1)
        features = h + self.mix(F.scaled_dot_product_attention(q, k, v, attn_mask=keep))
        return features, self.head(features)


def load_model(name: str, fixtures: pathlib.Path) -> ToyASR:
    model = ToyASR(CHECKPOINTS[name][0])
    with np.load(pathlib.Path(fixtures) / f"{name}.npz", allow_pickle=False) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return model.eval().requires_grad_(False)


def make_clip(rng: np.random.Generator, seconds: float = 1.0):
    """(wave, label per sample). Class 0 is silence, 1..8 are tones."""
    n = int(seconds * SAMPLE_RATE)
    wave, label, at, last = np.zeros(n), np.zeros(n, dtype=np.int64), int(rng.integers(400, 1600)), 0
    while True:
        length = int(rng.integers(1600, 3200))
        if at + length > n:
            break
        last = int(rng.choice([t for t in range(1, TONES + 1) if t != last]))
        t = np.arange(length) / SAMPLE_RATE
        wave[at:at + length] = np.hanning(length) ** 0.25 * np.sin(2 * math.pi * 250 * 1.35 ** last * t)
        label[at:at + length] = last
        at += length + int(rng.integers(800, 1600))
    wave += 0.1 * rng.standard_normal(n)
    wave = wave * np.exp(rng.uniform(-1, 1)) + rng.uniform(-0.2, 0.2)
    return torch.tensor(wave, dtype=torch.float32), torch.tensor(label)


def frame_labels(label, frames: int):
    """Class at the centre sample of each frame."""
    return label[..., 200 + 320 * torch.arange(frames)]


def transcript(classes) -> list[int]:
    """Merge repeats, then drop silence."""
    c = torch.unique_consecutive(torch.as_tensor(classes)).tolist()
    return [v for v in c if v != 0]


def token_errors(ref, hyp) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (r != h))
    return row[-1]
