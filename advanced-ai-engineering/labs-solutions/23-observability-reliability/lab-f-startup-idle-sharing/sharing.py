"""GPU sharing boundaries (Lesson 23.8) and the guarded sleep/wake plan."""
from __future__ import annotations

# What the module states. Values: True, False, or None where it states nothing.
# memory_isolation: separate memory / address space between clients.
# fault_containment: a fault in one client is documented as contained.
MATRIX = {
    "mig": {"memory_isolation": True, "fault_containment": True, "container_metrics": None},
    "mps": {"memory_isolation": True, "fault_containment": False, "container_metrics": None},
    "time_slicing": {"memory_isolation": False, "fault_containment": False, "container_metrics": False},
}

ORDER = ["serving", "admission_stopped", "drained", "sleeping", "waking", "ready", "serving"]


def acceptable(mode: str, require: list) -> bool:
    """True only if MATRIX states True for every required property. Unknown (None) is not
    True. Raise KeyError for an unknown mode or property."""
    return all([MATRIX[mode][r] is True for r in require])


def model_fits(weights_gb: float, kv_gb: float, overhead_gb: float, slice_gb: float) -> bool:
    return weights_gb + kv_gb + overhead_gb <= slice_gb


def check_plan(states: list, endpoints_public: bool) -> list:
    """Return a sorted list of violation codes for one sleep/wake cycle.

    "public_endpoint"  the sleep/wake development endpoints are reachable by users
    "bad_transition"   some step is not the next one in ORDER (skipping drain or the
                       readiness check, for example), or the cycle does not start and end
                       at "serving"
    """
    out = set()
    if endpoints_public:
        out.add("public_endpoint")
    if list(states) != ORDER:
        out.add("bad_transition")
    return sorted(out)
