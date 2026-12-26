"""Reference: a release gate that treats missing evidence as a failure."""
from __future__ import annotations

import math


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def decide(overall: dict, slices: dict, load: dict, limits: dict) -> dict:
    bad = []
    if _missing(overall["lo"]) or overall["lo"] <= limits["min_gain"]:
        bad.append("gain")
    for s in sorted(slices):
        if _missing(slices[s]["lo"]) or slices[s]["lo"] < -limits["max_slice_loss"]:
            bad.append(f"slice:{s}")
    if _missing(load["p99_ms"]) or load["p99_ms"] > limits["max_p99_ms"]:
        bad.append("p99")
    if _missing(load["within_slo"]) or load["within_slo"] < limits["min_within_slo"]:
        bad.append("within_slo")
    return {"decision": "hold" if bad else "release", "violations": bad}
