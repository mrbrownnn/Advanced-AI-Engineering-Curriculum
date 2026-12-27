"""Provided. The three configurations from Lessons 9.1, 9.3 and 9.6, and two edited stacks."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    name: str
    sample_rate: int      # Hz
    n_fft: int            # samples; also the window length here
    hop: int              # samples per frame
    padding: str          # "manual" = (n_fft - hop) / 2 per side, "center" = n_fft / 2 per side
    rates: tuple = ()     # transposed-convolution strides; empty for a Fourier head
    kernels: tuple = ()   # transposed-convolution kernel sizes


HIFIGAN_V1 = Config("HiFi-GAN V1", 22050, 1024, 256, "manual", (8, 8, 2, 2), (16, 16, 4, 4))
BIGVGAN_V2 = Config("BigVGAN v2 22 kHz", 22050, 1024, 256, "manual", (4, 4, 2, 2, 2, 2), (8, 8, 4, 4, 4, 4))
VOCOS = Config("Vocos mel 24 kHz", 24000, 1024, 256, "center")
CONFIGS = (HIFIGAN_V1, BIGVGAN_V2, VOCOS)

# For BREAK. No single rate of the stacks above can be edited to give 240 (240/256 = 15/16, so the
# edited rate must be a multiple of 16). This teaching stack has one such layer.
STACK_256 = replace(HIFIGAN_V1, name="teaching stack, product 256", rates=(16, 4, 2, 2), kernels=(32, 8, 4, 4))
STACK_240 = replace(STACK_256, name="teaching stack, product 240", rates=(15, 4, 2, 2), kernels=(31, 8, 4, 4))
STACK_240_ODD = replace(STACK_240, name="product 240, kernel left at 32", kernels=(32, 8, 4, 4))
