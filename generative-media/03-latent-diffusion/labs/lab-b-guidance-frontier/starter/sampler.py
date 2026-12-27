"""Deterministic (DDIM) sampling with guidance. You write this file."""
from __future__ import annotations


def sample(world, prompt_ids, w: float, steps: int, z_start, phi: float = 0.0, negative_ids=()):
    """Run the sampler from z_start [N, 48] and return clean latents [N, 48]. Do not change z_start.

    prompt_ids    ids that survived pack_prompt; toy_world.allowed_modes turns them into a condition
    negative_ids  condition of the unconditional branch; () is the empty prompt
    phi           guidance rescale, used only when guidance is on

    toy_world.schedule(steps) gives alpha-bar at each step and, last, 1. With `now` and `after`
    two neighbours, one step is:
        clean = (z - sqrt(1 - now) * eps) / sqrt(now)
        z     = sqrt(after) * clean + sqrt(1 - after) * eps
    Call world.denoise exactly once per step, with 2N rows when both branches are needed and
    N rows otherwise.
    """
    raise NotImplementedError("HINT: get w = 1 right first. It must equal plain conditional sampling.")
