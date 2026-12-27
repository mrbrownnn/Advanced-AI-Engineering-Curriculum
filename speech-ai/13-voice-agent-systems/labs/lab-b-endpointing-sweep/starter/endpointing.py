"""Endpointing policies and their two costs: cut-offs and delay. You write the TODOs. Times are ms."""
from __future__ import annotations

from dataclasses import dataclass

from traffic import WINDOW_MS


def survival(pause_ms, tau: float) -> float:
    """p(tau): the fraction of pauses that are at least tau long. 0.0 if there are no pauses."""
    raise NotImplementedError("HINT: count the pauses that reach tau.")


def p_cut(p: float, n: int) -> float:
    """Chance that a turn with n independent pauses is cut at least once."""
    raise NotImplementedError("HINT: one minus the chance that all n pauses are shorter.")


def predicted_cut_rate(pause_ms, pause_counts, tau: float) -> float:
    """Mean of p_cut over turns, with one pooled p(tau) and each turn's own pause count."""
    raise NotImplementedError("HINT: one p for all, then one P_cut per turn, then the mean.")


def smallest_tau(pause_ms, taus, n: int, limit: float) -> float | None:
    """The smallest candidate tau with p_cut(p(tau), n) <= limit, or None."""
    raise NotImplementedError("HINT: try the candidates in increasing order.")


class DynamicDelay:
    """LiveKit-style learned minimum delay (Lesson 13.2, the clip formula), for one caller."""

    def __init__(self, min_ms: float, max_ms: float, alpha: float = 0.9):
        self.min_ms, self.max_ms, self.alpha = min_ms, max_ms, alpha
        self.delay = min_ms

    def observe(self, pause_ms: float) -> float:
        """Learn from one pause and return the new delay. Pauses above max_ms are ignored."""
        raise NotImplementedError("HINT: mix, then clip. Ignored pauses change nothing.")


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
    raise NotImplementedError("HINT: for each segment, compute the fire time. Did the VAD notice new speech before it? Was the user done by then?")


def effective_tau(delay: float, params) -> float:
    """The shortest pause (as `debounce.pauses` measures it) that this delay turns into a cut-off.

    It follows from run_endpointer: write down when the endpoint fires and when the VAD notices
    that the user is back, both relative to the end of the speech. Use window counts, not seconds.
    """
    raise NotImplementedError("HINT: the VAD notices the user's return only after the start debounce.")
