"""What speculation saves and wastes, and which bookings are wrong. You write the functions."""
from __future__ import annotations


def expected_saving(q: float, f: float, delta_ms: float) -> float:
    """Expected latency saved per eager event, in ms, with the tool-cancel rule (Lesson 13.3)."""
    return q * (1 - f) * delta_ms


def expected_waste(q: float, f: float) -> float:
    """Expected wasted inferences per eager event, with the tool-cancel rule."""
    return (1 - q) + q * f


def measured_rates(logs) -> dict:
    """q, f and waste over all eager events of these logs.

    q = guesses_confirmed / eager.   f = confirmed_but_cancelled / guesses_confirmed.
    waste = early inferences that were not released / eager.
    Rates with a zero denominator are 0.0.
    """
    eager, confirmed = sum(x.eager for x in logs), sum(x.guesses_confirmed for x in logs)
    return {"eager": eager, "q": confirmed / eager if eager else 0.0,
            "f": sum(x.confirmed_but_cancelled for x in logs) / confirmed if confirmed else 0.0,
            "waste": 1 - sum(x.released for x in logs) / eager if eager else 0.0}


def stale_bookings(log) -> int:
    """Bookings that became real with a city the user does not finally want."""
    return sum(city != log.wanted for _, city in log.bookings)


def passed(log) -> bool:
    """Pass@1: exactly one booking, and it is the wanted city. True for turns without a tool
    if nothing was booked."""
    return [city for _, city in log.bookings] == ([log.wanted] if log.needs_tool else [])


def tool_latency(log) -> float | None:
    """First tool call minus the user's real end of speech. Negative: before the user was done."""
    return log.tool_calls[0] - log.end if log.tool_calls else None
