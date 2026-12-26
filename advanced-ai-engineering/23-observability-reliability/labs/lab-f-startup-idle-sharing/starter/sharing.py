"""GPU sharing boundaries (Lesson 23.8) and the guarded sleep/wake plan."""
from __future__ import annotations

# What the module states. Values: True, False, or None where it states nothing.
# memory_isolation: separate memory / address space between clients.
# fault_containment: a fault in one client is documented as contained.
# TODO: fill from Lesson 23.8. Keys: "mig", "mps", "time_slicing"; each maps
# "memory_isolation", "fault_containment", "container_metrics" to True, False or None.
MATRIX: dict = {}

ORDER = ["serving", "admission_stopped", "drained", "sleeping", "waking", "ready", "serving"]


def acceptable(mode: str, require: list) -> bool:
    """True only if MATRIX states True for every required property. Unknown (None) is not
    True. Raise KeyError for an unknown mode or property."""
    raise NotImplementedError("HINT: unknown is not a yes")


def model_fits(weights_gb: float, kv_gb: float, overhead_gb: float, slice_gb: float) -> bool:
    raise NotImplementedError("HINT: what has to fit besides weights?")


def check_plan(states: list, endpoints_public: bool) -> list:
    """Return a sorted list of violation codes for one sleep/wake cycle.

    "public_endpoint"  the sleep/wake development endpoints are reachable by users
    "bad_transition"   some step is not the next one in ORDER (skipping drain or the
                       readiness check, for example), or the cycle does not start and end
                       at "serving"
    """
    raise NotImplementedError("HINT: compare with the only allowed order")
