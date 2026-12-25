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
    changes = {"encoder_work": {"half_patches": True},
               "padding": {"mixed_shapes": False},
               "capacity": {"kv_capacity": config["kv_capacity"] * 2},
               "engine_allocation": {"kv_block": 16},
               "fragmentation": {"aged_entries": 0},
               "host": {"cpu_workers": config["cpu_workers"] * 4}}
    return {**config, **changes[hypothesis]}


def largest_free_mib(snapshot: dict) -> int:
    """Largest contiguous free range in [0, limit_mib), given live [offset, size] blocks."""
    edge, best = 0, 0
    for offset, size in sorted(snapshot["live"]):
        best = max(best, offset - edge)
        edge = max(edge, offset + size)
    return max(best, snapshot["limit_mib"] - edge)


def is_fragmented(snapshot: dict) -> bool:
    """True only if a failing request would fit in the total free memory
    (limit - allocated) but in no single free range. False when nothing failed."""
    want = snapshot["failing_mib"]
    if want is None:
        return False
    return largest_free_mib(snapshot) < want <= snapshot["limit_mib"] - snapshot["allocated_mib"]


def signature(hypothesis: str, healthy: dict, incident: dict) -> bool:
    """Is this hypothesis' own signal abnormal?

    encoder_work: encoder time per encoded slot >= 1.5 x healthy.
    padding: padded_over_valid >= 1.3.
    capacity: valid (not block-rounded) KV positions per batch exceed capacity.
    engine_allocation: kv_block_waste_share > 0.15.
    fragmentation: is_fragmented(incident snapshot).
    host: device idle per batch > 2 x healthy + 50 ms.
    """
    per_slot = lambda t: t["encoder_ms_per_batch"] / t["encoder_slots_per_batch"]
    return {
        "encoder_work": lambda: per_slot(incident) >= 1.5 * per_slot(healthy),
        "padding": lambda: incident["padded_over_valid"] >= 1.3,
        "capacity": lambda: incident["kv_valid_positions_per_batch"] > incident["kv_capacity_positions"],
        "engine_allocation": lambda: incident["kv_block_waste_share"] > 0.15,
        "fragmentation": lambda: is_fragmented(incident["snapshot"]),
        "host": lambda: incident["device_idle_ms_per_batch"] > 2 * healthy["device_idle_ms_per_batch"] + 50,
    }[hypothesis]()


def removes_symptom(healthy: dict, incident: dict, trial: dict) -> bool:
    """Did the trial remove at least 25 % of the incident's excess over healthy, for any symptom?

    Symptoms: oom_count, kv_refusals, ttft_p95_ms. A symptom counts only if the excess is
    positive; for ttft_p95_ms it must also exceed 10 % of the healthy value.
    """
    for key in ("oom_count", "kv_refusals", "ttft_p95_ms"):
        excess = incident[key] - healthy[key]
        floor = 0.10 * healthy[key] if key == "ttft_p95_ms" else 0
        if excess > floor and incident[key] - trial[key] >= 0.25 * excess:
            return True
    return False


def diagnose(healthy: dict, incident: dict, trials: dict) -> dict:
    """trials: {hypothesis: telemetry of the intervention run}.

    Returns {hypothesis: "supported" | "rejected" | "untested"} for all HYPOTHESES.
    A hypothesis with no trial is "untested", whatever its signature says.
    """
    out = {}
    for h in HYPOTHESES:
        if h not in trials:
            out[h] = "untested"
        else:
            ok = signature(h, healthy, incident) and removes_symptom(healthy, incident, trials[h])
            out[h] = "supported" if ok else "rejected"
    return out
