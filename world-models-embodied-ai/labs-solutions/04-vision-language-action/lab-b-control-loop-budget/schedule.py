"""When each chunk of actions runs, and how old its observation is."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    observed: float
    ready: float
    start: float
    idle: float


def run(calls, chunk: int, hz: float, mode: str, lead: float | None = None) -> list[Chunk]:
    if mode not in ("blocking", "overlapped"):
        raise ValueError(f"unknown mode {mode!r}")
    out: list[Chunk] = []
    for call in calls:
        if not out:
            out.append(Chunk(0.0, call, call, 0.0))
            continue
        start = out[-1].start
        end = start + chunk / hz
        if mode == "blocking":
            observed = end
        else:
            observed = start if lead is None else max(start, end - lead)
        ready = observed + call
        begin = max(end, ready)
        out.append(Chunk(observed, ready, begin, begin - end))
    return out


def action_times(chunks: list[Chunk], chunk: int, hz: float) -> tuple[list[float], list[float]]:
    observed = [c.observed for c in chunks for _ in range(chunk)]
    executed = [c.start + h / hz for c in chunks for h in range(chunk)]
    return observed, executed


def summary(chunks: list[Chunk], chunk: int, hz: float) -> dict[str, float]:
    later = chunks[1:]
    seconds = chunks[-1].start + chunk / hz - chunks[0].start
    late = sum(c.idle > 1e-9 for c in later)
    observed, executed = action_times(chunks, chunk, hz)
    ages = [e - o for o, e in zip(observed, executed)]
    return {"rate": len(chunks) * chunk / seconds, "late_share": late / len(later),
            "late_per_minute": 60 * late / seconds, "idle_share": sum(c.idle for c in later) / seconds,
            "mean_age": sum(ages) / len(ages), "max_age": max(ages) + 1 / hz}
