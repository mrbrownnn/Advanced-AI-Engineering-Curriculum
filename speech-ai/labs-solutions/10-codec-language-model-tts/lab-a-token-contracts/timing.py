"""From step counts to wall time (Lesson 10.1, "Interpretation and limits"). You write the TODOs.

All times are milliseconds. `clock` returns seconds, like time.perf_counter, so tests can
replace it. A model offers prefill(n), which sets the context to n positions, and step(),
which runs one AR step and grows the context by one.
"""
from __future__ import annotations

import statistics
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
    out = {}
    for n in contexts:
        model.prefill(n)
        model.step()
        times = []
        for _ in range(repeats):
            model.prefill(n)
            t0 = clock()
            model.step()
            times.append((clock() - t0) * 1000)
        out[n] = statistics.median(times)
    return out


def fit_step_cost(step_ms: dict[int, float]) -> StepCost:
    """Ordinary least squares line through (context, ms). Needs at least two contexts."""
    xs, ys = list(step_ms), list(step_ms.values())
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return StepCost(my - slope * mx, slope)


def predict_ar_ms(cost: StepCost, start_context: int, steps: int) -> float:
    """Total AR time. The first step attends to start_context positions, the next to one more."""
    return steps * cost.base_ms + cost.per_position_ms * (steps * start_context + steps * (steps - 1) / 2)


def time_generation_ms(model, start_context: int, steps: int, clock) -> float:
    """Wall ms of `steps` consecutive steps after an untimed prefill."""
    model.prefill(start_context)
    t0 = clock()
    for _ in range(steps):
        model.step()
    return (clock() - t0) * 1000


def real_time_factor(generation_ms: float, audio_s: float) -> float:
    """Generation time divided by audio duration; below 1 is faster than playback."""
    return generation_ms / 1000 / audio_s


def signed_error(predicted: float, measured: float) -> float:
    """Relative error against the measurement; positive means the prediction was too slow."""
    return predicted / measured - 1
