"""One device, first come first served, with optional batching. You write the body."""
from __future__ import annotations

from load import Done, batch_seconds


def serve(jobs, batch_max: int = 1, batch_wait_s: float = 0.0) -> list:
    """Run all jobs (sorted by ready time) and return one Done per job, in the same order.

    The device runs one batch at a time. The oldest waiting job opens a batch. The batch closes
    when batch_max jobs are ready, or when batch_wait_s has passed since the opening job became
    ready, whichever is first. It starts when it is closed AND the device is free. Jobs that become
    ready before the start still join, up to batch_max. A batch takes batch_seconds(jobs in it),
    and all its jobs finish together. With the defaults this is a plain queue.
    """
    raise NotImplementedError("HINT: keep one number, the time the device is free, and one index into jobs.")
