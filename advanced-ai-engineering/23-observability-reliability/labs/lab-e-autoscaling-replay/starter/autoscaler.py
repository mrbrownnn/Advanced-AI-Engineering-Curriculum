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
        raise NotImplementedError("HINT: follow the class docstring: update the history, then answer")


class KpaController:
    """Aggregate concurrency = sum of the measured values in a sample. Stable average over
    the samples of the last stable_window_s; panic average over the last
    max(panic_window_s, sample spacing) seconds. ready = pods with a value."""

    def __init__(self, target: float, stable_window_s: int = 60, panic_window_s: int = 6):
        self.state = KpaState(target, stable_window_s)
        self.stable_window_s, self.panic_window_s = stable_window_s, panic_window_s
        self.history: list = []

    def decide(self, t: int, sample) -> int:
        raise NotImplementedError("HINT: follow the class docstring: update the history, then answer")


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
    raise NotImplementedError("HINT: check conservation before reporting anything")
