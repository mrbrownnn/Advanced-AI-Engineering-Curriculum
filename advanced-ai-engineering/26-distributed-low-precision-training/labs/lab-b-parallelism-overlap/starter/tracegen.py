"""Provided. Builds a SYNTHETIC Chrome trace of one backward pass.

Kernels run on two compute streams. Each stream runs its own kernels in order. Collectives run
one at a time on a third stream. While a collective is active, every kernel runs slower by
`contention`. This is a model, not a recording of any device.
"""
from __future__ import annotations

# (name, stream, start no earlier than, quiet duration in ms, layer whose gradient it produces)
# The host is late with layer 3, so stream 0 stalls before it.
KERNELS = [(f"backward_layer{7 - i}", 0, 85.0 if i == 4 else 0.0, 15.0, 7 - i) for i in range(8)]
KERNELS += [(f"aux_{i}", 1, 15.0 * i + (25.0 if i > 3 else 0.0), 14.0, None) for i in range(8)]


def build(buckets: list[list[int]], ms_per_layer: float = 13.0, launch_ms: float = 3.0,
          contention: float = 1.0, collectives: bool = True) -> list[dict]:
    """Trace events. buckets[b] lists the layers whose gradients travel in bucket b.

    A collective lasts launch_ms + ms_per_layer * (layers in the bucket).
    """
    owner = {layer: b for b, layers in enumerate(buckets) for layer in layers}
    waiting = {b: set(layers) for b, layers in enumerate(buckets)}
    todo = {s: [k for k in KERNELS if k[1] == s] for s in (0, 1)}
    running: dict = {}          # stream -> [kernel, start, quiet work left]
    queue: list[int] = []
    comm = None                 # [bucket, start, end]
    now, events = 0.0, []

    def emit(name, cat, tid, start, end, args):
        events.append({"name": name, "cat": cat, "ph": "X", "pid": 0, "tid": tid,
                       "ts": round(start * 1000, 3), "dur": round((end - start) * 1000, 3), "args": args})

    while any(todo.values()) or running or queue or comm:
        for s in todo:
            if s not in running and todo[s] and todo[s][0][2] <= now + 1e-9:
                k = todo[s].pop(0)
                running[s] = [k, now, k[3]]
        if collectives and comm is None and queue:
            b = queue.pop(0)
            comm = [b, now, now + launch_ms + ms_per_layer * len(buckets[b])]
        rate = 1 / contention if comm else 1.0
        times = [now + r[2] / rate for r in running.values()] + ([comm[2]] if comm else [])
        times += [todo[s][0][2] for s in todo if s not in running and todo[s]]
        step = min(times) - now
        now += step
        for s, r in list(running.items()):
            r[2] -= step * rate
            if r[2] < 1e-9:
                (name, _, _, _, layer), start, _ = running.pop(s)
                b = owner.get(layer)
                emit(name, "compute", s, start, now, {} if b is None else {"grad_bucket": b})
                if b is not None:
                    waiting[b].discard(layer)
                    if not waiting[b] and collectives:
                        queue.append(b)
        if comm and comm[2] <= now + 1e-9:
            emit(f"allreduce_bucket{comm[0]}", "collective", 2, comm[1], now, {"bucket": comm[0]})
            comm = None
    return events
