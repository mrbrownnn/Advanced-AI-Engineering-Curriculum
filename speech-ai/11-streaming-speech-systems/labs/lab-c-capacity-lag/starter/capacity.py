"""RTF, capacity, lag slope and diagnosis (Lesson 11.4). You write the bodies. Times in seconds.

`done` lists hold load.Done objects: d.job.ready, d.job.service, d.lag.
"""
from __future__ import annotations


def stream_rtf(te: float, td: float, chunk_s: float, active_share: float = 1.0) -> float:
    """Device seconds per second of audio for one stream. `active_share` is the fraction of
    updates that a VAD gate lets through."""
    raise NotImplementedError("HINT: how many updates arrive per second of audio?")


def max_streams(rtf: float, u_max: float = 0.8) -> int:
    """Streams to admit on one device without batching. 0.8 / 0.2 must give 4 in floating point too."""
    raise NotImplementedError("HINT: a floor of a quotient that may land just below a whole number.")


def reprocessed_audio(chunk_s: float, updates: int) -> float:
    """Audio-seconds decoded after `updates` updates of a buffer that is never trimmed."""
    raise NotImplementedError("HINT: update j decodes j chunks.")


def predicted_slope(total_rtf: float) -> float:
    """Growth of lag in seconds per second of arrival time, for one first-come-first-served device."""
    raise NotImplementedError("HINT: what happens to the backlog when the load is below 1?")


def fit_slope(times, lags) -> float:
    """Least-squares slope of lag against time."""
    raise NotImplementedError("HINT: centre both, then one ratio.")


def service_growth(done) -> float:
    """Mean service time of the last quarter of updates (by ready time) over that of the first quarter."""
    raise NotImplementedError("HINT: service time, not lag. Queueing must not enter this number.")


def diagnose(alone, loaded, growth_limit: float = 1.3, slope_limit: float = 0.005) -> str:
    """"leak", "saturation" or "healthy", from the same stream type run alone and at peak load.

    leak:       service time grows by more than growth_limit for a stream that is ALONE
    saturation: no leak, and lag against ready time under load rises faster than slope_limit
    """
    raise NotImplementedError("HINT: a leak also raises lag under load. Which test must come first?")
