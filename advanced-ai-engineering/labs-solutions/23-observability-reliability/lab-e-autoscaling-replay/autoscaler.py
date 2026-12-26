"""Controllers built on the calculator, and the summary of one replay."""
from __future__ import annotations

from calculator import KpaState, hpa_recommend


class HpaController:
    """decide(t, sample) -> desired. Recommendation from hpa_recommend, then scale-down
    stabilization: return the HIGHEST recommendation made in the last stabilization_s
    seconds (including this one). Scale-up is therefore immediate."""

    def __init__(self, target: float, tolerance: float = 0.1, stabilization_s: int = 60):
        self.target, self.tolerance, self.stabilization_s = target, tolerance, stabilization_s
        self.history: list = []

    def decide(self, t: int, sample) -> int:
        rec = hpa_recommend(sample, self.target, self.tolerance, self.tolerance)
        self.history = [(at, r) for at, r in self.history if t - at < self.stabilization_s]
        self.history.append((t, rec))
        return max(r for _, r in self.history)


class KpaController:
    """Aggregate concurrency = sum of the measured values in a sample. Stable average over
    the samples of the last stable_window_s; panic average over the last
    max(panic_window_s, sample spacing) seconds. ready = pods with a value."""

    def __init__(self, target: float, stable_window_s: int = 60, panic_window_s: int = 6):
        self.state = KpaState(target, stable_window_s)
        self.stable_window_s, self.panic_window_s = stable_window_s, panic_window_s
        self.history: list = []

    def decide(self, t: int, sample) -> int:
        total = sum(v for v in sample if v is not None)
        self.history = [(at, v) for at, v in self.history if t - at < self.stable_window_s]
        self.history.append((t, total))
        stable = sum(v for _, v in self.history) / len(self.history)
        recent = [v for at, v in self.history if t - at < self.panic_window_s]
        ready = sum(v is not None for v in sample)
        return self.state.step(t, stable, sum(recent) / len(recent), ready)


def summarize(result: dict, needed: int, burst_start: int) -> dict:
    """result is cluster.simulate's output. Raise ValueError if the request counts do not
    conserve: offered == on_time + late + rejected + timeout + cancelled + unfinished.

    offered_miss      share of offered requests that were not served on time
    time_to_capacity  seconds from burst_start to the first second with ready >= needed
                      (None if never)
    peak_queue, peak_wait_s
    idle_replica_s    sum over seconds of (current - useful), in replica-seconds
    replica_s         sum of current
    """
    c, tl = result["counts"], result["timeline"]
    parts = sum(c[k] for k in ("on_time", "late", "rejected", "timeout", "cancelled", "unfinished"))
    if parts != c["offered"]:
        raise ValueError(f"requests do not conserve: {parts} != {c['offered']}")
    reached = next((r["t"] - burst_start for r in tl if r["t"] >= burst_start and r["ready"] >= needed), None)
    return {"offered_miss": 1 - c["on_time"] / c["offered"] if c["offered"] else 0.0,
            "time_to_capacity": reached,
            "peak_queue": max(r["queue"] for r in tl),
            "peak_wait_s": max(r["oldest_wait"] for r in tl),
            "idle_replica_s": sum(r["current"] - r["useful"] for r in tl),
            "replica_s": sum(r["current"] for r in tl)}
