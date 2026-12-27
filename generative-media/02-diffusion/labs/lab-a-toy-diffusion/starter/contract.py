"""A configuration guard for the three contracts (section 03). You write this file."""
from __future__ import annotations

SHARED = ("num_train_timesteps", "beta_schedule", "prediction_type", "data_range")


def mismatches(checkpoint: dict, sampler: dict) -> list[str]:
    """Names of the fields that make this sampler unsafe for this checkpoint, or [].

    checkpoint   the SHARED fields, as recorded at training time
    sampler      the SHARED fields, plus "first_timestep", the 0-based index where it starts
    A SHARED field is reported when the two sides differ. It is also reported when the
    checkpoint does not record it (absent or None), even if the sampler has no value either.
    "first_timestep" is reported when sampling does not start at the last trained step, or
    when that cannot be decided. Order: SHARED order, then "first_timestep".
    """
    raise NotImplementedError("HINT: an unknown training setting is a finding, not a match.")
