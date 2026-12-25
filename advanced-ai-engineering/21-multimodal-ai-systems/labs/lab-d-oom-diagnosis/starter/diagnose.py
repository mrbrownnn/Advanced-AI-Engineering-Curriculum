"""Discriminating diagnosis of a multimodal OOM or TTFT regression (Lesson 21.5).

Inputs are telemetry dicts from service.run. A hypothesis is supported only when BOTH
hold: its signature signal is abnormal in the incident, and its one intervention removes
part of the symptom.
"""
from __future__ import annotations

HYPOTHESES = ("encoder_work", "padding", "capacity", "engine_allocation", "fragmentation", "host")


def intervene(hypothesis: str, config: dict) -> dict:
    """A copy of config with the ONE change that tests this hypothesis.

    encoder_work: half_patches = True. padding: mixed_shapes = False.
    capacity: kv_capacity doubled. engine_allocation: kv_block = 16.
    fragmentation: aged_entries = 0 (fresh process). host: cpu_workers x 4.
    Raises KeyError for an unknown hypothesis. Never mutates the argument.
    """
    raise NotImplementedError("HINT: One change per hypothesis; return a new dict.")


def largest_free_mib(snapshot: dict) -> int:
    """Largest contiguous free range in [0, limit_mib), given live [offset, size] blocks."""
    raise NotImplementedError("HINT: Sort the live blocks and look between them, and after the last one.")


def is_fragmented(snapshot: dict) -> bool:
    """True only if a failing request would fit in the total free memory
    (limit - allocated) but in no single free range. False when nothing failed."""
    raise NotImplementedError("HINT: Reserved minus allocated is not evidence by itself. Which two sizes must you compare?")


def signature(hypothesis: str, healthy: dict, incident: dict) -> bool:
    """Is this hypothesis' own signal abnormal?

    encoder_work: encoder time per encoded slot >= 1.5 x healthy.
    padding: padded_over_valid >= 1.3.
    capacity: valid (not block-rounded) KV positions per batch exceed capacity.
    engine_allocation: kv_block_waste_share > 0.15.
    fragmentation: is_fragmented(incident snapshot).
    host: device idle per batch > 2 x healthy + 50 ms.
    """
    raise NotImplementedError("HINT: Which number would look normal if this hypothesis were false?")


def removes_symptom(healthy: dict, incident: dict, trial: dict) -> bool:
    """Did the trial remove at least 25 % of the incident's excess over healthy, for any symptom?

    Symptoms: oom_count, kv_refusals, ttft_p95_ms. A symptom counts only if the excess is
    positive; for ttft_p95_ms it must also exceed 10 % of the healthy value.
    """
    raise NotImplementedError("HINT: Compare the drop with the incident's excess over the healthy run.")


def diagnose(healthy: dict, incident: dict, trials: dict) -> dict:
    """trials: {hypothesis: telemetry of the intervention run}.

    Returns {hypothesis: "supported" | "rejected" | "untested"} for all HYPOTHESES.
    A hypothesis with no trial is "untested", whatever its signature says.
    """
    raise NotImplementedError("HINT: Both the signal and the intervention must agree; no trial means no verdict.")
