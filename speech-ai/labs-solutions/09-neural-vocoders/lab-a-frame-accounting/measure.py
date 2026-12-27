"""Provided. Runs real PyTorch operators and reports the lengths they return.

The networks are untrained or have fixed weights. Only lengths, durations and frequencies are read.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)


def stft(x: torch.Tensor, cfg, padding: str | None = None) -> torch.Tensor:
    """Complex STFT [bins, frames] with the config's padding rule, or with `padding`."""
    window = torch.hann_window(cfg.n_fft)
    if (padding or cfg.padding) == "center":
        return torch.stft(x, cfg.n_fft, cfg.hop, window=window, center=True, return_complex=True)
    pad = (cfg.n_fft - cfg.hop) // 2
    x = F.pad(x[None, None], (pad, pad), mode="reflect")[0, 0]
    return torch.stft(x, cfg.n_fft, cfg.hop, window=window, center=False, return_complex=True)


def upsampler_lengths(rates, kernels, frames: int) -> list[int]:
    """Lengths after each ConvTranspose1d (padding = (k - u) // 2), starting with `frames`."""
    x, lengths = torch.zeros(1, 1, frames), [frames]
    for u, k in zip(rates, kernels):
        x = F.conv_transpose1d(x, torch.zeros(1, 1, k), stride=u, padding=(k - u) // 2)
        lengths.append(x.shape[-1])
    return lengths


def fourier_head_length(cfg, frames: int, trim: str) -> int:
    """Samples from an inverse STFT. trim="same" cuts (n_fft - hop) / 2 per side; "center" uses torch.istft."""
    spec = torch.ones(cfg.n_fft // 2 + 1, frames, dtype=torch.complex64)
    window = torch.hann_window(cfg.n_fft)
    if trim == "center":
        return torch.istft(spec, cfg.n_fft, cfg.hop, window=window, center=True).shape[-1]
    pieces = torch.fft.irfft(spec, dim=0) * window[:, None]
    full = F.fold(pieces[None], (1, (frames - 1) * cfg.hop + cfg.n_fft), (1, cfg.n_fft), stride=(1, cfg.hop))
    pad = (cfg.n_fft - cfg.hop) // 2
    return full[0, 0, 0, pad:-pad].shape[-1]


def waveform_path(rates, kernels, x: np.ndarray) -> np.ndarray:
    """A periodic signal that already exists at frame rate, upsampled by the stack.

    Each layer is a ConvTranspose1d whose fixed kernel does linear interpolation.
    """
    y = torch.tensor(x, dtype=torch.float32)[None, None]
    for u, k in zip(rates, kernels):
        n = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
        y = F.conv_transpose1d(y, torch.clamp(1 - n.abs() / u, min=0)[None, None], stride=u, padding=(k - u) // 2)
    return y[0, 0].numpy()


def frame_path(rates, f0_hz: np.ndarray, sample_rate: int) -> np.ndarray:
    """The pitch is a VALUE inside each frame, as in a mel. An oscillator at the output rate reads it."""
    per_sample = np.repeat(f0_hz, int(np.prod(rates)))
    return np.sin(2 * np.pi * np.cumsum(per_sample) / sample_rate)


def peak_hz(y: np.ndarray, sample_rate: float) -> float:
    """Frequency of the strongest component, refined between FFT bins."""
    n = 4 * len(y)
    mag = np.log(np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)), n)) + 1e-12)
    i = int(np.argmax(mag[1:-1])) + 1
    a, b, c = mag[i - 1: i + 2]
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) * sample_rate / n
