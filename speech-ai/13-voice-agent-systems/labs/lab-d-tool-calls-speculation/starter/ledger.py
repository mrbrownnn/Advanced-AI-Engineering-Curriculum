"""What speculation saves and wastes, and which bookings are wrong. You write the functions."""
from __future__ import annotations


def expected_saving(q: float, f: float, delta_ms: float) -> float:
    """Expected latency saved per eager event, in ms, with the tool-cancel rule (Lesson 13.3)."""
    raise NotImplementedError("HINT: only a confirmed guess that needs no tool saves time.")


def expected_waste(q: float, f: float) -> float:
    """Expected wasted inferences per eager event, with the tool-cancel rule."""
    raise NotImplementedError("HINT: add the two ways in which an early inference is lost.")


def measured_rates(logs) -> dict:
    """q, f and waste over all eager events of these logs.

    q = guesses_confirmed / eager.   f = confirmed_but_cancelled / guesses_confirmed.
    waste = early inferences that were not released / eager.
    Rates with a zero denominator are 0.0.
    """
    raise NotImplementedError("HINT: sum the counters over the logs first, then divide.")


def stale_bookings(log) -> int:
    """Bookings that became real with a city the user does not finally want."""
    raise NotImplementedError("HINT: compare each booked city with the wanted one.")


def passed(log) -> bool:
    """Pass@1: exactly one booking, and it is the wanted city. True for turns without a tool
    if nothing was booked."""
    raise NotImplementedError("HINT: compare the whole list of booked cities.")


def tool_latency(log) -> float | None:
    """First tool call minus the user's real end of speech. Negative: before the user was done."""
    raise NotImplementedError("HINT: use the first call.")
