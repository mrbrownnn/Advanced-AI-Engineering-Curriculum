"""One device, first come first served, with optional batching. Reference."""
from __future__ import annotations

from load import Done, batch_seconds


def serve(jobs, batch_max=1, batch_wait_s=0.0):
    done, free, i = [], 0.0, 0
    while i < len(jobs):
        close = jobs[i].ready + batch_wait_s
        full = i + batch_max - 1
        if full < len(jobs):
            close = min(close, jobs[full].ready)
        start = max(free, close)
        n = 1
        while n < batch_max and i + n < len(jobs) and jobs[i + n].ready <= start:
            n += 1
        group = jobs[i:i + n]
        free = start + batch_seconds(group)
        done += [Done(j, start, free, n) for j in group]
        i += n
    return done
