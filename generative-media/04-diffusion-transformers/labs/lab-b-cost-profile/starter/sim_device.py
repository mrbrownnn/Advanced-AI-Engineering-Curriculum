"""Provided. A simulated accelerator with a work queue, and a DiT service that runs on it.

SIMULATION. Every constant below is an assumption chosen for this lab. It is not a
measurement or a specification of any device, and DECODE_FLOPS_PER_PIXEL is not a VAE's.
Like a real accelerator, the device returns to the host as soon as work is queued.
"""
from __future__ import annotations

from dataclasses import dataclass

from cost_model import forward_flops, score_bytes, tokens

SUSTAINED_FLOPS = 40e12         # FLOP/s reached on large matrix products
BANDWIDTH = 1e12                # bytes/s to device memory
LAUNCH_SECONDS = 1e-3           # host time to queue one forward pass
MEMORY = 16 * 2 ** 30           # bytes
WEIGHT_BYTES = 675_129_632 * 2  # DiT-XL/2 in 16-bit precision
DECODE_FLOPS_PER_PIXEL = 8e6
DECODE_BYTES_PER_PIXEL = 1024   # peak activation memory of the decoder


class OutOfMemory(RuntimeError):
    pass


class SimDevice:
    def __init__(self):
        self._host = self._queue_end = 0.0

    def now(self) -> float:
        """Host clock, seconds."""
        return self._host

    def submit(self, seconds: float) -> None:
        """Queue work that keeps the device busy for `seconds`. The host waits only for the launch."""
        self._host += LAUNCH_SECONDS
        self._queue_end = max(self._queue_end, self._host) + seconds

    def synchronize(self) -> None:
        """Block the host until the queue is empty."""
        self._host = max(self._host, self._queue_end)


@dataclass(frozen=True)
class SimDiT:
    """DiT-XL/2 shapes at one resolution."""
    pixels: int
    fused: bool = True
    width: int = 1152
    depth: int = 28
    heads: int = 16

    def _check_memory(self, activations: int) -> None:
        if WEIGHT_BYTES + activations > MEMORY:
            raise OutOfMemory(f"{(WEIGHT_BYTES + activations) / 2 ** 30:.1f} GiB needed")

    def denoise(self, device: SimDevice, samples: int) -> None:
        N = tokens(self.pixels)
        seconds = samples * forward_flops(N, self.width, self.depth) / SUSTAINED_FLOPS
        if not self.fused:
            scores = score_bytes(N, self.heads, samples)
            self._check_memory(2 * scores)                          # scores and their softmax
            seconds += self.depth * 4 * scores / BANDWIDTH          # write and read both
        device.submit(seconds)

    def decode(self, device: SimDevice, images: int) -> None:
        self._check_memory(images * self.pixels ** 2 * DECODE_BYTES_PER_PIXEL)
        device.submit(images * self.pixels ** 2 * DECODE_FLOPS_PER_PIXEL / SUSTAINED_FLOPS)
