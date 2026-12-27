"""Provided. A second implementation of the same contract: torch, float32, torch.stft.

It plays the role of the other library in Lab D. The mel matrix is passed in, so a wrong
matrix on your side cannot hide here. It returns the same stage names as your harness.
"""
from __future__ import annotations

import numpy as np
import torch


def stages(x: np.ndarray, bank: np.ndarray, n_fft: int = 400, hop: int = 160) -> dict:
    audio = torch.from_numpy(np.asarray(x, dtype=np.float32))
    win = torch.hann_window(n_fft)
    half = n_fft // 2
    padded = torch.nn.functional.pad(audio[None, None], (half, half), mode="reflect")[0, 0]
    power = torch.stft(audio, n_fft, hop, window=win, return_complex=True)[..., :-1].abs() ** 2
    filters = torch.from_numpy(bank.astype(np.float32))
    mel = filters @ power.contiguous()
    log = torch.clamp(mel, min=1e-10).log10()
    out = (torch.maximum(log, log.max() - 8.0) + 4.0) / 4.0
    values = {"padded": padded, "window": win, "power": power, "filters": filters, "mel": mel, "log": log, "output": out}
    return {k: v.numpy() for k, v in values.items()}
