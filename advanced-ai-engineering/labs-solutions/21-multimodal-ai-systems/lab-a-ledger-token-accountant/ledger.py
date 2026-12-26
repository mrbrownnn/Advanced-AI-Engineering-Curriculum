"""Stage ledger: spans on one clock, critical path, and a first-output prediction (Lesson 21.1).

A span is a dict {"name": str, "start": float, "end": float, "deps": [names]}, in ms.
"deps" lists the spans that had to finish before this one could start (data or worker).
"""
from __future__ import annotations


def sum_of_spans(spans: list[dict]) -> float:
    """Total work: the sum of all durations (ms). Overlap is counted every time."""
    return sum(s["end"] - s["start"] for s in spans)


def busy_union(spans: list[dict]) -> float:
    """Length (ms) of the union of all span intervals. Shared time counts once, gaps do not count."""
    total, hi = 0.0, float("-inf")
    for s in sorted(spans, key=lambda s: s["start"]):
        if s["end"] > hi:
            total += s["end"] - max(s["start"], hi)
            hi = s["end"]
    return total


def unledgered_ms(spans: list[dict], t_arrive: float, t_emit: float) -> float:
    """First-output time minus the busy union: time no declared stage accounts for.

    Raises ValueError if a span starts before t_arrive or ends after t_emit
    (usually a sign of two unmapped clocks).
    """
    if any(s["start"] < t_arrive - 1e-9 or s["end"] > t_emit + 1e-9 for s in spans):
        raise ValueError("span outside [t_arrive, t_emit]: check the clock mapping")
    return (t_emit - t_arrive) - busy_union(spans)


def critical_path(spans: list[dict]) -> list[str]:
    """Names, in time order, of the chain the request actually waited on.

    Start at the span that ends last. Repeatedly step to the dependency that finished
    last (that is the one that released this span), until a span has no dependencies.
    """
    by_name = {s["name"]: s for s in spans}
    node = max(spans, key=lambda s: s["end"])
    path = [node["name"]]
    while node["deps"]:
        node = max((by_name[d] for d in node["deps"]), key=lambda s: s["end"])
        path.append(node["name"])
    return path[::-1]


def predict_timeline(costs: dict, n_images: int, cpu_workers: int) -> list[dict]:
    """Planned spans for one request with n_images, starting at t = 0.

    costs keys (ms): decode, processor, queue, encoder, projector, prefill, emit.
    Rules: every image is decoded+processed on one of cpu_workers CPU workers (one span
    "prep<i>" of decode+processor ms), images taken in order by the first free worker.
    Then the request queues for the device once ("queue", after prep0, a fixed wait).
    One encoder runs images in order ("enc<i>"), needing prep<i> and the queue done.
    Then "projector" (once, for all images), "prefill", "emit", strictly in series.
    With n_images == 0: queue, prefill, emit only.
    """
    spans: list[dict] = []
    prep_cost = costs["decode"] + costs["processor"]
    free = [(0.0, None)] * cpu_workers
    for i in range(n_images):
        k = min(range(cpu_workers), key=lambda j: free[j][0])
        start, prev = free[k]
        spans.append({"name": f"prep{i}", "start": start, "end": start + prep_cost,
                      "deps": [prev] if prev else []})
        free[k] = (start + prep_cost, f"prep{i}")

    ends = {s["name"]: s["end"] for s in spans}

    def add(name, duration, deps):
        start = max((ends[d] for d in deps), default=0.0)
        spans.append({"name": name, "start": start, "end": start + duration, "deps": deps})
        ends[name] = start + duration

    add("queue", costs["queue"], ["prep0"] if n_images else [])
    last = "queue"
    for i in range(n_images):
        add(f"enc{i}", costs["encoder"], [f"prep{i}", last])
        last = f"enc{i}"
    if n_images:
        add("projector", costs["projector"], [last])
        last = "projector"
    add("prefill", costs["prefill"], [last])
    add("emit", costs["emit"], ["prefill"])
    return spans
