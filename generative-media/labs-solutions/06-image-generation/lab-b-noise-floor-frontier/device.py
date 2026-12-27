"""Provided. ASSUMED stage times and a simulated accelerator. Nothing here is a measurement.

The numbers extend the worked example of Lesson GM6.4: 40 ms for a denoiser call on one
element, 60 ms on two, 15 ms of text encoding, 60 ms of VAE decoding.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Times:
    """Milliseconds per call, as a function of the batch size n."""
    denoiser_base: float = 20.0
    denoiser_per_element: float = 20.0

    def denoiser(self, n: int) -> float:
        return self.denoiser_base + self.denoiser_per_element * n

    def text(self, n: int) -> float:
        return 10.0 + 5.0 * n

    def vae(self, n: int) -> float:
        return 60.0 * n


class Accelerator:
    """Launching work returns to the host at once. The device finishes the work later.

    launch(stage)  queue one call of a stage
    sync()         block the host until the device is idle
    now()          host clock in ms
    The first call of every stage also compiles it.
    """
    LAUNCH_MS, COMPILE_MS = 0.1, 800.0

    def __init__(self, stage_ms: dict):
        self.stage_ms, self.compiled = dict(stage_ms), set()
        self._host = self._device = 0.0

    def launch(self, stage: str) -> None:
        self._host += self.LAUNCH_MS
        cost = self.stage_ms[stage] + (0 if stage in self.compiled else self.COMPILE_MS)
        self.compiled.add(stage)
        self._device = max(self._device, self._host) + cost

    def sync(self) -> None:
        self._host = max(self._host, self._device)

    def now(self) -> float:
        return self._host


def service_times(model_ms: float, count: int, rng, *, retry_share: float = 0.02, retry_ms: float = 400.0):
    """Per-request service time: the model, a 25 ms safety check, and a rare slow retry of that check."""
    return model_ms + 25.0 + retry_ms * (rng.random(count) < retry_share)


def poisson_arrivals(per_second: float, count: int, rng):
    return np.cumsum(rng.exponential(1000.0 / per_second, count))
