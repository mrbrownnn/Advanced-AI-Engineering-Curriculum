"""Provided. Two small UNTRAINED vocoder-shaped networks with real compute and real context.

Both map [1, 80, frames] to exactly hop * frames samples. Their output is noise-like, so nothing here
says anything about sound quality. Their timing and their chunk-edge behaviour are real.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

HOP, SAMPLE_RATE, N_MELS = 256, 22050, 80


class TimeDomain(nn.Module):
    """HiFi-GAN-shaped: rates 8, 8, 2, 2, with one residual pair per stage. Channels halve per stage."""

    def __init__(self, channels: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.pre = nn.Conv1d(N_MELS, channels, 7, padding=3)
        self.up, self.res = nn.ModuleList(), nn.ModuleList()
        for u in (8, 8, 2, 2):
            self.up.append(nn.ConvTranspose1d(channels, channels // 2, 2 * u, u, padding=u // 2))
            channels //= 2
            self.res.append(nn.ModuleList(nn.Conv1d(channels, channels, 3, padding=d, dilation=d) for d in (1, 3)))
        self.post = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, mel):
        x = self.pre(mel)
        for up, res in zip(self.up, self.res):
            x = up(F.leaky_relu(x, 0.1))
            for conv in res:
                x = x + conv(F.leaky_relu(x, 0.1))
        return torch.tanh(self.post(F.leaky_relu(x)))[0, 0]


class FourierHead(nn.Module):
    """Vocos-shaped: every convolution runs at the frame rate, then an inverse STFT with trim "same"."""

    def __init__(self, channels: int, layers: int = 3, n_fft: int = 1024, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.n_fft = n_fft
        self.pre = nn.Conv1d(N_MELS, channels, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv1d(channels, channels, 3, padding=1) for _ in range(layers))
        self.head = nn.Conv1d(channels, n_fft + 2, 1)
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, mel):
        x = self.pre(mel)
        for block in self.blocks:
            x = x + block(F.gelu(x))
        log_mag, phase = self.head(x)[0].chunk(2)
        spec = torch.polar(torch.exp(log_mag).clamp(max=100), phase * 3)
        window = self.window.to(log_mag.dtype)
        pieces = torch.fft.irfft(spec, self.n_fft, dim=0) * window[:, None]
        size, pad = (1, (mel.shape[-1] - 1) * HOP + self.n_fft), (self.n_fft - HOP) // 2
        audio, envelope = (F.fold(p[None], size, (1, self.n_fft), stride=(1, HOP))[0, 0, 0, pad:-pad]
                           for p in (pieces, (window ** 2)[:, None].expand_as(pieces)))
        return audio / envelope


def features(frames: int, seed: int = 0) -> torch.Tensor:
    """Smooth random log-mel-like input [1, 80, frames]."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, N_MELS, frames + 4, generator=g)
    return F.avg_pool1d(x, 5, 1) * 2 - 4


def build(kind: str, channels: int, dtype=torch.float32):
    """An eval-mode callable: mel -> samples, without gradients."""
    net = {"time-domain": TimeDomain, "Fourier": FourierHead}[kind](channels).to(dtype).eval()

    def run(mel):
        with torch.inference_mode():
            return net(mel.to(dtype)).to(torch.float32)
    return run
