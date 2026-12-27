"""Reference: component cost model, stage timing, queueing, and the frontier (Lesson GM6.4)."""
from __future__ import annotations

import numpy as np


def image_ms(times, steps: int, *, cfg: bool, b: int = 1, batched: bool = True, guided_steps: int | None = None) -> float:
    guided = (steps if guided_steps is None else guided_steps) if cfg else 0
    per_guided = times.denoiser(2 * b) if batched else 2 * times.denoiser(b)
    denoise = (steps - guided) * times.denoiser(b) + guided * per_guided
    return (denoise + times.text(b) + times.vae(b)) / b


def time_stages(device, stages, *, repeats: int, warmup: int) -> dict:
    out = {name: [] for name in stages}
    for r in range(warmup + repeats):
        for name in stages:
            device.sync()
            start = device.now()
            device.launch(name)
            device.sync()
            if r >= warmup:
                out[name].append(device.now() - start)
    return out


def fifo_latency(arrival_ms, service_ms):
    free, out = 0.0, []
    for a, s in zip(arrival_ms, service_ms, strict=True):
        free = max(free, a) + s
        out.append(free - a)
    return np.array(out)


def gain_at(slow_ms, fast_ms, q: float) -> float:
    return float(np.quantile(slow_ms, q) / np.quantile(fast_ms, q))


def frontier(points: dict) -> list:
    keep = [k for k, (c, d) in points.items()
            if not any(c2 <= c and d2 <= d and (c2 < c or d2 < d) for c2, d2 in points.values())]
    return sorted(keep, key=lambda k: points[k][0])
