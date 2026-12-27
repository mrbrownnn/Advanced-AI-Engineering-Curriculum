"""A toy vocoder backbone for Labs C and E. Not part of any exercise.

A small network learns the inverse of ONE mel contract: log-mel frame -> log STFT magnitude, f0 and
voicing of the same frame. It is trained by regression in seconds. It is not HiFi-GAN, BigVGAN or
Vocos, and no number from it is a result about them. Uses your melspec.py from Lab B.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from contract import MelContract, stft_power1
from melspec import log_mel

torch.set_num_threads(1)
MAG_FLOOR = 1e-4          # below what the mel log floors can still see


def frame_centres(frames: int, c: MelContract) -> np.ndarray:
    """Sample index at the middle of each frame."""
    return np.arange(frames) * c.hop + (c.hop // 2 if c.padding == "manual" else 0)


def frame_targets(audio, f0, c: MelContract):
    """(log magnitude [frames, bins], f0 [frames] in Hz with 0 = unvoiced)."""
    mag = np.log(np.maximum(stft_power1(audio, c), MAG_FLOOR)).T
    return mag, f0[np.minimum(frame_centres(len(mag), c), len(f0) - 1)]


class Backbone(torch.nn.Module):
    def __init__(self, c: MelContract, seed: int = 0, width: int = 256):
        super().__init__()
        torch.manual_seed(seed)
        self.contract = c
        self.net = torch.nn.Sequential(torch.nn.Linear(c.n_mels, width), torch.nn.GELU(),
                                       torch.nn.Linear(width, width), torch.nn.GELU(),
                                       torch.nn.Linear(width, c.n_fft // 2 + 3))
        self.register_buffer("stats", torch.tensor([0.0, 1.0]))      # one mean and one scale, fixed at first fit

    def forward(self, mel):                                         # [frames, n_mels]
        return self.net((mel - self.stats[0]) / self.stats[1])

    def predict(self, mel: np.ndarray):
        """mel [n_mels, frames] -> (log magnitude [frames, bins], f0 Hz, voicing probability)."""
        with torch.no_grad():
            y = self(torch.tensor(mel.T, dtype=torch.float32)).double().numpy()
        return y[:, :-2], 120 * np.exp(np.clip(y[:, -2], -1.5, 2.5)), 1 / (1 + np.exp(-y[:, -1]))


def loss(pred, mag, f0):
    voiced = (f0 > 0).float()
    pitch = ((pred[:, -2] - torch.log(f0.clamp(min=1) / 120)).abs() * voiced).sum() / voiced.sum().clamp(min=1)
    voicing = torch.nn.functional.binary_cross_entropy_with_logits(pred[:, -1], voiced)
    return (pred[:, :-2] - mag).abs().mean() + 2 * pitch + 0.3 * voicing


def fit(model: Backbone, mel, mag, f0, steps: int, lr: float = 2e-3, seed: int = 0, batch: int = 256) -> Backbone:
    """Return a trained COPY. mel [frames, n_mels], mag [frames, bins], f0 [frames]."""
    first = float(model.stats[0]) == 0.0
    model = copy.deepcopy(model)
    mel, mag, f0 = (torch.tensor(np.asarray(a), dtype=torch.float32) for a in (mel, mag, f0))
    if first:
        model.stats[:] = torch.stack([mel.mean(), mel.std()])
    opt = torch.optim.Adam(model.parameters(), lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr * 0.05)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(mel), (batch,), generator=g)
        opt.zero_grad()
        loss(model(mel[i]), mag[i], f0[i]).backward()
        opt.step()
        schedule.step()
    return model


def train_on_audio(c: MelContract, clips, steps: int = 500, seed: int = 0) -> Backbone:
    """clips: [(audio, f0 per sample)]. Mels come from the same audio (ground-truth mels)."""
    parts = [(log_mel(a, c).T, *frame_targets(a, f, c)) for a, f in clips]
    return fit(Backbone(c, seed), *(np.concatenate(p) for p in zip(*parts)), steps=steps, seed=seed)
