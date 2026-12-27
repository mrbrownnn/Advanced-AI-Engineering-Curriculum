"""Endpointing policies and their two costs: cut-offs and delay. You write the TODOs. Times are ms."""
from __future__ import annotations

from dataclasses import dataclass

from traffic import WINDOW_MS


def survival(pause_ms, tau: float) -> float:
    """p(tau): the fraction of pauses that are at least tau long. 0.0 if there are no pauses."""
    pause_ms = list(pause_ms)
    return sum(x >= tau for x in pause_ms) / len(pause_ms) if pause_ms else 0.0


def p_cut(p: float, n: int) -> float:
    """Chance that a turn with n independent pauses is cut at least once."""
    return 1 - (1 - p) ** n


def predicted_cut_rate(pause_ms, pause_counts, tau: float) -> float:
    """Mean of p_cut over turns, with one pooled p(tau) and each turn's own pause count."""
    p = survival(pause_ms, tau)
    return sum(p_cut(p, n) for n in pause_counts) / len(pause_counts)


def smallest_tau(pause_ms, taus, n: int, limit: float) -> float | None:
    """The smallest candidate tau with p_cut(p(tau), n) <= limit, or None."""
    return next((t for t in sorted(taus) if p_cut(survival(pause_ms, t), n) <= limit), None)


class DynamicDelay:
    """LiveKit-style learned minimum delay (Lesson 13.2, the clip formula), for one caller."""

    def __init__(self, min_ms: float, max_ms: float, alpha: float = 0.9):
        self.min_ms, self.max_ms, self.alpha = min_ms, max_ms, alpha
        self.delay = min_ms

    def observe(self, pause_ms: float) -> float:
        """Learn from one pause and return the new delay. Pauses above max_ms are ignored."""
        if pause_ms <= self.max_ms:
            mixed = self.alpha * self.delay + (1 - self.alpha) * pause_ms
            self.delay = min(max(mixed, self.min_ms), self.max_ms)
        return self.delay


@dataclass(frozen=True)
class Outcome:
    false_alarms: int                # endpoints that fired before the user had finished
    t_eot: float | None              # delay of the real endpoint, or None if there was none

    @property
    def cut(self) -> bool:
        return self.false_alarms > 0


def run_endpointer(segs, delays, true_end: float) -> Outcome:
    """Play one turn. delays[i] is the wait that applies after segment i.

    The wait starts when the VAD declares QUIET, and fires at quiet_at + delay. New speech
    stops it only when the VAD declares SPEAKING again. A tie fires.
    A fire before true_end is a false alarm. The turn then goes on, so one turn can have several.
    The first fire at or after true_end ends the turn: t_eot = fire - true_end.
    """
    alarms = 0
    for i, (seg, delay) in enumerate(zip(segs, delays, strict=True)):
        fire = seg.quiet_at + delay
        if i + 1 < len(segs) and segs[i + 1].speaking_at < fire:
            continue
        if fire >= true_end:
            return Outcome(alarms, fire - true_end)
        alarms += 1
    return Outcome(alarms, None)


def effective_tau(delay: float, params) -> float:
    """The shortest pause (as `debounce.pauses` measures it) that this delay turns into a cut-off.

    It follows from run_endpointer: write down when the endpoint fires and when the VAD notices
    that the user is back, both relative to the end of the speech. Use window counts, not seconds.
    """
    return delay + (params.stop_windows - params.start_windows) * WINDOW_MS
