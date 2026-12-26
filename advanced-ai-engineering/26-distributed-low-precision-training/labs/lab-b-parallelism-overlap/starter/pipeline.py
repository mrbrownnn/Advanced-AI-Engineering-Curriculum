"""Pipeline schedules (Lesson 26.3). You write the TODOs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    stage: int
    kind: str           # "F" or "B"
    micro: int
    start: float
    end: float


def bubble(p: int, m: int, v: int = 1) -> float:
    """Pipeline bubble as a share of IDEAL compute time: p stages, m microbatches, v chunks per rank."""
    raise NotImplementedError("HINT: Lesson 26.3, step 4 and step 6.")


def idle_fraction(beta: float) -> float:
    """Idle time as a share of ELAPSED time."""
    raise NotImplementedError("HINT: elapsed time is ideal time plus idle time.")


def stage_order(stage: int, p: int, m: int) -> list[tuple[str, int]]:
    """The order in which one stage works under 1F1B, as ("F", i) and ("B", i).

    Stage 0 is first in forward. Warmup: a stage runs forwards until the first backward can reach
    it, so stage k holds at most p - k microbatches (or m, if that is smaller). Then it alternates
    one backward and one forward. At the end it drains the remaining backwards.
    """
    raise NotImplementedError("HINT: how many forwards does the LAST stage run before its first backward? And the first stage?")


def simulate_1f1b(forward: list[float], backward: list[float], m: int, hop: float = 0.0) -> list[Slot]:
    """Run 1F1B with per-stage times and a transfer time `hop` between neighbours.

    Every stage follows stage_order and starts each task as early as possible. F(i) needs F(i) of
    the previous stage plus a hop. B(i) needs B(i) of the next stage plus a hop. On the last stage
    B(i) needs only its own F(i).
    """
    raise NotImplementedError("HINT: a task starts at the later of two times: the stage is free, and the input has arrived.")


def peak_in_flight(slots: list[Slot], stage: int) -> int:
    """Most microbatches whose activations this stage holds at once (forward started, backward not ended)."""
    raise NotImplementedError("HINT: add one when a forward starts and take one away when its backward ends. Order matters in a tie.")
