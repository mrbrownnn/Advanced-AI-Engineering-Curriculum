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
    return (p - 1) / (m * v)


def idle_fraction(beta: float) -> float:
    """Idle time as a share of ELAPSED time."""
    return beta / (1 + beta)


def stage_order(stage: int, p: int, m: int) -> list[tuple[str, int]]:
    """The order in which one stage works under 1F1B, as ("F", i) and ("B", i).

    Stage 0 is first in forward. Warmup: a stage runs forwards until the first backward can reach
    it, so stage k holds at most p - k microbatches (or m, if that is smaller). Then it alternates
    one backward and one forward. At the end it drains the remaining backwards.
    """
    hold = min(p - stage, m)
    order = [("F", i) for i in range(hold)]
    for i in range(m):
        order.append(("B", i))
        if hold + i < m:
            order.append(("F", hold + i))
    return order


def simulate_1f1b(forward: list[float], backward: list[float], m: int, hop: float = 0.0) -> list[Slot]:
    """Run 1F1B with per-stage times and a transfer time `hop` between neighbours.

    Every stage follows stage_order and starts each task as early as possible. F(i) needs F(i) of
    the previous stage plus a hop. B(i) needs B(i) of the next stage plus a hop. On the last stage
    B(i) needs only its own F(i).
    """
    p = len(forward)
    orders = [stage_order(k, p, m) for k in range(p)]
    done: dict[tuple[int, str, int], float] = {}
    free, pos, slots = [0.0] * p, [0] * p, []
    while len(slots) < 2 * m * p:
        for k in range(p):
            while pos[k] < 2 * m:
                kind, i = orders[k][pos[k]]
                source = (k - 1, "F", i) if kind == "F" else (k + 1, "B", i)
                if kind == "F" and k == 0:
                    arrival = 0.0
                elif kind == "B" and k == p - 1:
                    arrival = done[k, "F", i]
                elif source in done:
                    arrival = done[source] + hop
                else:
                    break
                start = max(free[k], arrival)
                end = start + (forward if kind == "F" else backward)[k]
                done[k, kind, i] = free[k] = end
                slots.append(Slot(k, kind, i, start, end))
                pos[k] += 1
    return slots


def peak_in_flight(slots: list[Slot], stage: int) -> int:
    """Most microbatches whose activations this stage holds at once (forward started, backward not ended)."""
    change = [(s.start, 1) if s.kind == "F" else (s.end, -1) for s in slots if s.stage == stage]
    now = best = 0
    for _, d in sorted(change):
        now += d
        best = max(best, now)
    return best
