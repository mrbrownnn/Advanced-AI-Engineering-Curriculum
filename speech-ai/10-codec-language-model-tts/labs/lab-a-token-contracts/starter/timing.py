"""From step counts to wall time (Lesson 10.1, "Interpretation and limits"). You write the TODOs.

All times are milliseconds. `clock` returns seconds, like time.perf_counter, so tests can
replace it. A model offers prefill(n), which sets the context to n positions, and step(),
which runs one AR step and grows the context by one.
"""
from __future__ import annotations


from dataclasses import dataclass


@dataclass(frozen=True)
class StepCost:
    """Cost of one AR step at context n: base_ms + per_position_ms * n."""
    base_ms: float
    per_position_ms: float


def measure_step_ms(model, contexts, repeats: int, clock) -> dict[int, float]:
    """Median ms of one step at each context.

    For each context: one untimed prefill and step as warm-up, then `repeats` times a
    fresh prefill (untimed) and one timed step. Nothing except step() is inside the timer.
    """
    raise NotImplementedError("HINT: prepare the context first, then start the timer. Which statistic survives a rare spike?")


def fit_step_cost(step_ms: dict[int, float]) -> StepCost:
    """Ordinary least squares line through (context, ms). Needs at least two contexts."""
    raise NotImplementedError("HINT: a straight line, context on x and ms on y.")


def predict_ar_ms(cost: StepCost, start_context: int, steps: int) -> float:
    """Total AR time. The first step attends to start_context positions, the next to one more."""
    raise NotImplementedError("HINT: sum an arithmetic series. The context grows by one per step.")


def time_generation_ms(model, start_context: int, steps: int, clock) -> float:
    """Wall ms of `steps` consecutive steps after an untimed prefill."""
    raise NotImplementedError("HINT: read the clock twice, not twice per step.")


def real_time_factor(generation_ms: float, audio_s: float) -> float:
    """Generation time divided by audio duration; below 1 is faster than playback."""
    raise NotImplementedError("HINT: check the units of both arguments.")


def signed_error(predicted: float, measured: float) -> float:
    """Relative error against the measurement; positive means the prediction was too slow."""
    raise NotImplementedError("HINT: divide by the measurement, keep the sign.")
