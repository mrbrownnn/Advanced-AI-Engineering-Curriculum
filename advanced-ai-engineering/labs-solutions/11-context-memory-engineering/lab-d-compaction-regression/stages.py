"""Stage attribution and latency accounting (Lessons 11.5 and 11.6).

Reference implementation.
"""
from __future__ import annotations

STAGES = ("stored", "valid", "selected", "placed", "used")


def reached(trace) -> int:
    """How many stages the needed event passed in a row, from 0 to 5.

    trace.probe.needed is the event; trace.stored, .valid, .selected and .placed are sets of
    events; "used" means trace.answer equals trace.probe.expected. A later stage counts only when
    every earlier one passed.
    """
    need = trace.probe.needed
    flags = [need in trace.stored, need in trace.valid, need in trace.selected, need in trace.placed,
             trace.answer == trace.probe.expected]
    n = 0
    for ok in flags:
        if not ok:
            break
        n += 1
    return n


def earliest_failure(trace) -> str | None:
    """Name of the first stage that failed, or None when all five passed."""
    n = reached(trace)
    return STAGES[n] if n < 5 else None


def stage_counts(traces) -> list[int]:
    """[N0, N1, ..., N5]: probes, then the probes that reached each stage."""
    r = [reached(t) for t in traces]
    return [sum(x >= k for x in r) for k in range(6)]


def conditional_rates(counts: list[int]) -> list[float | None]:
    """[p1, ..., p5] with p_k = N_k / N_(k-1); None where the denominator is 0.
    Raise ValueError if a count is larger than the one before it."""
    if any(b > a for a, b in zip(counts, counts[1:])):
        raise ValueError("counts are not nested")
    return [b / a if a else None for a, b in zip(counts, counts[1:])]


def chain_and_end_to_end(traces) -> dict:
    """{"chain_rate", "end_to_end_rate", "bypass"}.

    chain_rate: fraction of probes that succeeded through the memory path (N5 / N0).
    end_to_end_rate: fraction of probes answered correctly, whatever the path.
    bypass: number of correct answers that did not come through the memory path.
    """
    n = len(traces)
    chain = stage_counts(traces)[5]
    correct = sum(t.answer == t.probe.expected for t in traces)
    return {"chain_rate": chain / n, "end_to_end_rate": correct / n, "bypass": correct - chain}


def delta_e2e(compress_ms: float, model_compressed_ms: float, model_original_ms: float) -> float:
    """Change in end-to-end latency in ms (Lesson 11.5). Negative means that compaction is faster."""
    return compress_ms + model_compressed_ms - model_original_ms


def fifo_times(arrivals: list[float], services: list[float]) -> list[float]:
    """Time in system (waiting + service) of each request at one server that works in arrival order.

    arrivals are non-decreasing times in ms; services[i] is the service time of request i.
    """
    free, out = 0.0, []
    for a, s in zip(arrivals, services):
        free = max(a, free) + s
        out.append(free - a)
    return out
