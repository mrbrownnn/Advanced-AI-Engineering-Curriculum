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
    raise NotImplementedError(
        "HINT: when does the first batch leave the last stage, and how far behind is "
        "each other one?")


def ring_cycle(stage_ms, hop_ms, batches: int) -> float:
    """Decode ring: predicted time between two steps of the same batch (= TPOT).

    stage_ms[i] is the time of stage i. hop_ms[i] is the hop after stage i; the last one brings
    the sampled token back to stage 0. A hop does not occupy a stage.
    """
    raise NotImplementedError("HINT: one bound comes from a single batch, the other from the busiest stage.")


def simulate_ring(work, hop_ms, batches: int, steps: int) -> list[Span]:
    """Run `batches` batches for `steps` decode steps each. Do not use ring_cycle here.

    work(batch, step, stage) -> ms. All batches are ready for stage 0 at time 0; the lower batch
    number goes first. A stage runs one Span at a time, in order of arrival, and starts as soon as
    it is free and has work. Step k+1 of a batch arrives at stage 0 after step k has left the last
    stage and the last hop is over. Return all spans, in any order.
    """
    raise NotImplementedError(
        "HINT: keep a heap of arrivals. Take the earliest one, run it, push where that "
        "batch arrives next.")


def simulate_one_shot(work, hop_ms, batches: int) -> list[Span]:
    """Prefill: each batch passes once. work(batch, stage) -> ms."""
    raise NotImplementedError("HINT: this is a ring that stops after one step.")


def steady_state(spans, stages: int, skip_steps: int) -> dict:
    """Measure a ring timeline after the start-up phase.

    For each batch, take the end times of the last stage for steps skip_steps .. last.
    cycle_ms        mean gap between two of these ends, over all batches
    steps_per_s     batches / cycle, in batch-steps per second
    utilization     per stage: busy ms per batch-step (steps after skip_steps) * batches / cycle
    """
    raise NotImplementedError(
        "HINT: the first steps include the queue at stage 0. A mean gap needs only the "
        "first and the last end.")
