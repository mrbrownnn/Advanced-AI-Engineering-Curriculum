"""Reference: stage-wise parity between two frontends (Lessons 2.5-2.6)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from banks import filter_bank
from framing import pad, power_spectrogram, window
from logfloor import DROP, log_energy

STAGES = ("padded", "window", "power", "filters", "mel", "log", "output")


@dataclass(frozen=True)
class Contract:
    """Provided. Every field that this harness can vary. The defaults follow Whisper (Lesson 2.6)."""
    n_fft: int = 400
    hop: int = 160
    window: str = "hann_periodic"      # names from framing.window
    pad_mode: str = "reflect"          # "reflect" or "zeros"; framing is always centered
    trim_last: bool = True             # drop the last frame of the power spectrogram
    n_mels: int = 80
    mel_scale: str = "slaney"
    norm: str | None = "slaney"
    log_base: str = "log10"            # "log10" or "ln"
    relative_floor: bool = True        # floor at peak - 8
    affine: bool = True                # (x + 4) / 4


def finish(log_e, c, peak=None):
    if c.relative_floor:
        log_e = np.maximum(log_e, (log_e.max() if peak is None else peak) - DROP)
    return (log_e + 4) / 4 if c.affine else log_e


def run_stages(x, c):
    win = window(c.n_fft, c.window)
    power = power_spectrogram(x, win, c.hop, "center", c.pad_mode)
    if c.trim_last:
        power = power[:, :-1]
    bank = filter_bank(c.n_mels, c.n_fft, scale=c.mel_scale, norm=c.norm)
    mel = bank @ power
    log_e = log_energy(mel, c.log_base)
    return {"padded": pad(x, c.n_fft, c.pad_mode), "window": win, "power": power, "filters": bank, "mel": mel,
            "log": log_e, "output": finish(log_e, c)}


def stage_diffs(a, b):
    out = {}
    for name in STAGES:
        if a[name].shape != b[name].shape:
            out[name] = float("inf")
            continue
        gap = float(np.abs(a[name] - b[name]).max())
        out[name] = gap if name in ("log", "output") else gap / (float(np.abs(b[name]).max()) or 1.0)
    return out


def first_divergent(diffs, tolerance):
    return next((name for name in STAGES if not diffs[name] <= tolerance), None)


def extract_batch(clips, c, peak_over="sample"):
    longest = max(len(x) for x in clips)
    logs = [run_stages(np.pad(x, (0, longest - len(x))), c)["log"] for x in clips]
    shared = max(log_e.max() for log_e in logs) if peak_over == "batch" else None
    return np.stack([finish(log_e, c, shared) for log_e in logs])


def mfcc(log_e, n_mfcc, lifter=0):
    m = len(log_e)
    k, n = np.arange(n_mfcc)[:, None], np.arange(m)[None]
    basis = np.sqrt(2 / m) * np.cos(np.pi * k * (2 * n + 1) / (2 * m))
    basis[0] = np.sqrt(1 / m)
    out = basis @ log_e
    if lifter:
        out *= 1 + np.sin(np.pi * (k + 1) / lifter) * lifter / 2
    return out
