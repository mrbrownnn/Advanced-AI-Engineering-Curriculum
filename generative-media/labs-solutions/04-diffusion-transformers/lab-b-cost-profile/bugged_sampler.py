"""Generate a batch of images and report where the time went.

The report feeds the capacity dashboard: denoise_s and decode_s are the two stages, and
total_s is what the caller waits for.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageReport:
    denoise_s: float
    decode_s: float
    total_s: float
    forward_calls: int


def generate(device, model, steps: int, guided: bool, images: int = 1) -> StageReport:
    """Run `steps` denoiser calls (guidance as one doubled batch), then one decode."""
    samples = images * (2 if guided else 1)
    device.synchronize()
    start = device.now()
    for _ in range(steps):
        model.denoise(device, samples)
    device.synchronize()
    denoised = device.now()
    model.decode(device, images)
    device.synchronize()
    end = device.now()
    return StageReport(denoised - start, end - denoised, end - start, steps)
