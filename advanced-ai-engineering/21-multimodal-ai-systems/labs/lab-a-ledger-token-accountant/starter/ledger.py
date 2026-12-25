"""Stage ledger: spans on one clock, critical path, and a first-output prediction (Lesson 21.1).

A span is a dict {"name": str, "start": float, "end": float, "deps": [names]}, in ms.
"deps" lists the spans that had to finish before this one could start (data or worker).
"""
from __future__ import annotations


def sum_of_spans(spans: list[dict]) -> float:
    """Total work: the sum of all durations (ms). Overlap is counted every time."""
    raise NotImplementedError("HINT: This is total work, not waiting time.")


def busy_union(spans: list[dict]) -> float:
    """Length (ms) of the union of all span intervals. Shared time counts once, gaps do not count."""
    raise NotImplementedError("HINT: Sort by start and count each instant once.")


def unledgered_ms(spans: list[dict], t_arrive: float, t_emit: float) -> float:
    """First-output time minus the busy union: time no declared stage accounts for.

    Raises ValueError if a span starts before t_arrive or ends after t_emit
    (usually a sign of two unmapped clocks).
    """
    raise NotImplementedError("HINT: Compare the request's wall time with the time some stage was running.")


def critical_path(spans: list[dict]) -> list[str]:
    """Names, in time order, of the chain the request actually waited on.

    Start at the span that ends last. Repeatedly step to the dependency that finished
    last (that is the one that released this span), until a span has no dependencies.
    """
    raise NotImplementedError("HINT: Walk backwards: which dependency released each span?")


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
    raise NotImplementedError("HINT: A span starts when its slowest dependency (data or worker) ends.")
