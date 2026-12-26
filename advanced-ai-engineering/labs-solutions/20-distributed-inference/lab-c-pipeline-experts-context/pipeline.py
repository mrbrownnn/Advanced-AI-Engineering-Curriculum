"""Forward-only pipelines (Lesson 20.4). You write this file. All times are in milliseconds.

There is no backward work anywhere: a stage does nothing but forward passes.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """One piece of work on one stage. A simulated timeline is a list of these."""
    stage: int
    batch: int
    step: int
    start: float
    end: float


def one_shot_elapsed(stage_ms: float, stages: int, batches: int) -> float:
    """Time for `batches` batches to pass once through equal stages. Hop time is ignored."""
    return (batches + stages - 1) * stage_ms


def ring_cycle(stage_ms, hop_ms, batches: int) -> float:
    """Decode ring: predicted time between two steps of the same batch (= TPOT).

    stage_ms[i] is the time of stage i. hop_ms[i] is the hop after stage i; the last one brings
    the sampled token back to stage 0. A hop does not occupy a stage.
    """
    return max(sum(stage_ms) + sum(hop_ms), batches * max(stage_ms))


def simulate_ring(work, hop_ms, batches: int, steps: int) -> list[Span]:
    """Run `batches` batches for `steps` decode steps each. Do not use ring_cycle here.

    work(batch, step, stage) -> ms. All batches are ready for stage 0 at time 0; the lower batch
    number goes first. A stage runs one Span at a time, in order of arrival, and starts as soon as
    it is free and has work. Step k+1 of a batch arrives at stage 0 after step k has left the last
    stage and the last hop is over. Return all spans, in any order.
    """
    stages = len(hop_ms)
    free, spans, order = [0.0] * stages, [], batches
    heap = [(0.0, b, b, 0, 0) for b in range(batches)]
    while heap:
        ready, _, b, k, i = heapq.heappop(heap)
        start = max(ready, free[i])
        end = free[i] = start + work(b, k, i)
        spans.append(Span(i, b, k, start, end))
        i += 1
        if i == stages:
            i, k = 0, k + 1
        if k < steps:
            heapq.heappush(heap, (end + hop_ms[i - 1], order, b, k, i))
            order += 1
    return spans


def simulate_one_shot(work, hop_ms, batches: int) -> list[Span]:
    """Prefill: each batch passes once. work(batch, stage) -> ms."""
    return simulate_ring(lambda b, k, i: work(b, i), hop_ms, batches, 1)


def steady_state(spans, stages: int, skip_steps: int) -> dict:
    """Measure a ring timeline after the start-up phase.

    For each batch, take the end times of the last stage for steps skip_steps .. last.
    cycle_ms        mean gap between two of these ends, over all batches
    steps_per_s     batches / cycle, in batch-steps per second
    utilization     per stage: busy ms per batch-step (steps after skip_steps) * batches / cycle
    """
    ends = {}
    for s in spans:
        if s.stage == stages - 1 and s.step >= skip_steps:
            ends.setdefault(s.batch, []).append(s.end)
    gaps = [(max(e) - min(e)) / (len(e) - 1) for e in ends.values()]
    cycle, batches = sum(gaps) / len(gaps), len(ends)
    busy = [[s.end - s.start for s in spans if s.stage == i and s.step > skip_steps] for i in range(stages)]
    return {"cycle_ms": cycle, "steps_per_s": 1000 * batches / cycle,
            "utilization": [batches * sum(b) / len(b) / cycle for b in busy]}
