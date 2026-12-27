"""Reference: a configuration guard for the three contracts (section 03)."""
from __future__ import annotations

SHARED = ("num_train_timesteps", "beta_schedule", "prediction_type", "data_range")


def mismatches(checkpoint: dict, sampler: dict) -> list[str]:
    bad = [f for f in SHARED if checkpoint.get(f) is None or checkpoint.get(f) != sampler.get(f)]
    steps, first = checkpoint.get("num_train_timesteps"), sampler.get("first_timestep")
    if steps is None or first != steps - 1:
        bad.append("first_timestep")
    return bad
