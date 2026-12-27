"""Reference: guidance arithmetic, request cost, and the sampling loop (Lesson GM6.1)."""
from __future__ import annotations

import torch

from nets import ABAR, NULL, T


def cfg(eps_u, eps_c, w: float):
    return eps_u + w * (eps_c - eps_u)


def steps_run(steps: int, strength: float) -> int:
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    return min(int(steps * strength), steps)


def _guided_indices(steps, strength, w, guided):
    first, last = guided if guided is not None else (0, steps)
    return {i for i in range(steps - steps_run(steps, strength), steps) if w > 1 and first <= i < last}


def request_cost(steps: int, w: float, *, strength: float = 1.0, guided=None, batched: bool = True) -> tuple[int, int]:
    run, extra = steps_run(steps, strength), len(_guided_indices(steps, strength, w, guided))
    return run + extra, run if batched else run + extra


def schedule(steps: int) -> list[int]:
    return [T - 1 - i * (T - 1) // steps for i in range(steps)]


def add_noise(x0, noise, t: int):
    return ABAR[t].sqrt() * x0 + (1 - ABAR[t]).sqrt() * noise


def ddim_step(x, eps, t: int, t_next: int | None):
    x0 = (x - (1 - ABAR[t]).sqrt() * eps) / ABAR[t].sqrt()
    return x0 if t_next is None else add_noise(x0, eps, t_next)


@torch.no_grad()
def generate(model, noise, prompt, *, steps=30, w=1.0, negative=None, guided=None, init=None, strength=1.0,
             control=None, control_scale=1.0, batched=True):
    if control is not None and control.shape != noise.shape:
        raise ValueError(f"control map {tuple(control.shape)} does not match the image {tuple(noise.shape)}")
    if init is None and strength != 1.0:
        raise ValueError("strength needs an init image")
    ts, start = schedule(steps), steps - steps_run(steps, strength)
    if start == steps:
        return init.clone()
    x = noise if init is None else add_noise(init, noise, ts[start])
    other = torch.full_like(prompt, NULL) if negative is None else negative
    with_cfg = _guided_indices(steps, strength, w, guided)
    b = len(noise)

    def call(x, t, p, c):
        kw = {} if c is None else {"control": c, "control_scale": control_scale}
        return model(x, torch.full((len(x),), t), p, **kw)

    for i in range(start, steps):
        t = ts[i]
        if i not in with_cfg:
            eps = call(x, t, prompt, control)
        elif batched:
            both = None if control is None else torch.cat([control] * 2)
            eps_u, eps_c = call(torch.cat([x] * 2), t, torch.cat([other, prompt]), both).split(b)
            eps = cfg(eps_u, eps_c, w)
        else:
            eps = cfg(call(x, t, other, control), call(x, t, prompt, control), w)
        x = ddim_step(x, eps, t, ts[i + 1] if i + 1 < steps else None)
    return x
