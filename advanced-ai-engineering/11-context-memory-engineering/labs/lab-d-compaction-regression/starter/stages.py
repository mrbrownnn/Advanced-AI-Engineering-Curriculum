"""Stage attribution and latency accounting (Lessons 11.5 and 11.6).

Fill the functions that raise NotImplementedError.
"""
from __future__ import annotations

STAGES = ("stored", "valid", "selected", "placed", "used")


def reached(trace) -> int:
    """How many stages the needed event passed in a row, from 0 to 5.

    trace.probe.needed is the event; trace.stored, .valid, .selected and .placed are sets of
    events; "used" means trace.answer equals trace.probe.expected. A later stage counts only when
    every earlier one passed.
    """
    raise NotImplementedError('HINT: an event can be in the prompt without having been selected; may that count as "placed"?')


def earliest_failure(trace) -> str | None:
    """Name of the first stage that failed, or None when all five passed."""
    raise NotImplementedError('HINT: this is one lookup once you know how far the event came')


def stage_counts(traces) -> list[int]:
    """[N0, N1, ..., N5]: probes, then the probes that reached each stage."""
    raise NotImplementedError('HINT: every count must be a subset of the one before it')


def conditional_rates(counts: list[int]) -> list[float | None]:
    """[p1, ..., p5] with p_k = N_k / N_(k-1); None where the denominator is 0.
    Raise ValueError if a count is larger than the one before it."""
    raise NotImplementedError('HINT: a rate above 1 means that the two counts describe different populations')


def chain_and_end_to_end(traces) -> dict:
    """{"chain_rate", "end_to_end_rate", "bypass"}.

    chain_rate: fraction of probes that succeeded through the memory path (N5 / N0).
    end_to_end_rate: fraction of probes answered correctly, whatever the path.
    bypass: number of correct answers that did not come through the memory path.
    """
    raise NotImplementedError('HINT: Lesson 11.6 step 3 gets 0.47 and 0.50 from the same 200 probes')


def delta_e2e(compress_ms: float, model_compressed_ms: float, model_original_ms: float) -> float:
    """Change in end-to-end latency in ms (Lesson 11.5). Negative means that compaction is faster."""
    raise NotImplementedError('HINT: three measured times; the token ratio is not one of them')


def fifo_times(arrivals: list[float], services: list[float]) -> list[float]:
    """Time in system (waiting + service) of each request at one server that works in arrival order.

    arrivals are non-decreasing times in ms; services[i] is the service time of request i.
    """
    raise NotImplementedError('HINT: a request starts when it has arrived AND the previous one has finished')
