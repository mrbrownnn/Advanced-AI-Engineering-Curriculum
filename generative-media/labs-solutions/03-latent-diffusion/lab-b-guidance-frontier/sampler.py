"""Deterministic sampling with guidance (reference)."""
from __future__ import annotations

import numpy as np

from guidance import guide, needs_uncond, rescale
from toy_world import allowed_modes, schedule


def sample(world, prompt_ids, w: float, steps: int, z_start, phi: float = 0.0, negative_ids=()):
    z = np.array(z_start, dtype=float)
    n = len(z)
    cond, uncond = (np.repeat(allowed_modes(ids)[None], n, axis=0) for ids in (prompt_ids, negative_ids))
    abars = schedule(steps)
    for now, after in zip(abars[:-1], abars[1:]):
        if needs_uncond(w):
            both = world.denoise(np.concatenate([z, z]), now, np.concatenate([uncond, cond]))
            eps = guide(both[:n], both[n:], w)
            if phi > 0:
                eps = rescale(eps, both[n:], phi)
        else:
            eps = world.denoise(z, now, cond)
        clean = (z - np.sqrt(1 - now) * eps) / np.sqrt(now)
        z = np.sqrt(after) * clean + np.sqrt(1 - after) * eps
    return z
