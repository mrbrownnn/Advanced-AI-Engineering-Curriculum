"""Cross-stream timing on a shared reference clock (Lesson 21.4). Seconds unless stated.

A sender report is a tuple (rtp_sr, t_sr): media timestamp (32-bit ticks) and the
reference time (s) of the same sampling instant.
"""
from __future__ import annotations

_WRAP = 2**32


def tick_delta(rtp: int, rtp_sr: int) -> int:
    """Signed ticks from rtp_sr to rtp on a 32-bit clock, in [-2**31, 2**31)."""
    raise NotImplementedError("HINT: A small step across the wrap must stay small, in both directions.")


def to_reference(rtp: int, sr: tuple, rate_hz: float) -> float:
    """Sampling instant on the reference clock. Valid across wrap and for items before the report."""
    raise NotImplementedError("HINT: t_sr plus the ticks since the report, converted to seconds.")


def skew_ms(video_ref_s: float, audio_ref_s: float) -> float:
    """Video minus audio, in ms. Positive: the video sample was taken later."""
    raise NotImplementedError("HINT: State the sign convention: video minus audio.")


def estimate_rate(sr_first: tuple, sr_second: tuple) -> float:
    """Effective clock rate (ticks/s) from two sender reports less than half a wrap apart.

    Raises ValueError if the reference time did not advance.
    """
    raise NotImplementedError("HINT: Ticks elapsed over reference seconds elapsed.")


def window_index(t_ref: float, origin_s: float, length_s: float) -> int:
    """Index of the half-open window [origin + k*length, origin + (k+1)*length) holding t_ref."""
    raise NotImplementedError("HINT: Half-open: the end boundary belongs to the next window.")


def window_waits(items: list[dict], origin_s: float, length_s: float, lookahead_s: float = 0.0) -> dict:
    """When each window can be emitted, and how long after its nominal end that is.

    items: [{"stream", "t_ref", "arrival_s"}]. A window is complete when every item whose
    t_ref falls in it has arrived, and never before its end; lookahead_s is added after.
    Returns {window_index: {"emit_s", "wait_s" (emit - window end), "last_stream"}}
    where last_stream is the stream of the item that arrived last.
    """
    raise NotImplementedError("HINT: The slowest item in the window decides when it is complete.")
