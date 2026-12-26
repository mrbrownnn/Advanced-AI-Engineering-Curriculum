"""Cross-stream timing on a shared reference clock (Lesson 21.4). Seconds unless stated.

A sender report is a tuple (rtp_sr, t_sr): media timestamp (32-bit ticks) and the
reference time (s) of the same sampling instant.
"""
from __future__ import annotations

_WRAP = 2**32


def tick_delta(rtp: int, rtp_sr: int) -> int:
    """Signed ticks from rtp_sr to rtp on a 32-bit clock, in [-2**31, 2**31)."""
    return (rtp - rtp_sr + _WRAP // 2) % _WRAP - _WRAP // 2


def to_reference(rtp: int, sr: tuple, rate_hz: float) -> float:
    """Sampling instant on the reference clock. Valid across wrap and for items before the report."""
    rtp_sr, t_sr = sr
    return t_sr + tick_delta(rtp, rtp_sr) / rate_hz


def skew_ms(video_ref_s: float, audio_ref_s: float) -> float:
    """Video minus audio, in ms. Positive: the video sample was taken later."""
    return (video_ref_s - audio_ref_s) * 1000.0


def estimate_rate(sr_first: tuple, sr_second: tuple) -> float:
    """Effective clock rate (ticks/s) from two sender reports less than half a wrap apart.

    Raises ValueError if the reference time did not advance.
    """
    (rtp_a, t_a), (rtp_b, t_b) = sr_first, sr_second
    if t_b <= t_a:
        raise ValueError("second report must be later than the first")
    return tick_delta(rtp_b, rtp_a) / (t_b - t_a)


def window_index(t_ref: float, origin_s: float, length_s: float) -> int:
    """Index of the half-open window [origin + k*length, origin + (k+1)*length) holding t_ref."""
    return int((t_ref - origin_s) // length_s)


def window_waits(items: list[dict], origin_s: float, length_s: float, lookahead_s: float = 0.0) -> dict:
    """When each window can be emitted, and how long after its nominal end that is.

    items: [{"stream", "t_ref", "arrival_s"}]. A window is complete when every item whose
    t_ref falls in it has arrived, and never before its end; lookahead_s is added after.
    Returns {window_index: {"emit_s", "wait_s" (emit - window end), "last_stream"}}
    where last_stream is the stream of the item that arrived last.
    """
    last: dict = {}
    for it in items:
        k = window_index(it["t_ref"], origin_s, length_s)
        if k not in last or it["arrival_s"] > last[k]["arrival_s"]:
            last[k] = it
    out = {}
    for k in sorted(last):
        end = origin_s + (k + 1) * length_s
        emit = max(end, last[k]["arrival_s"]) + lookahead_s
        out[k] = {"emit_s": emit, "wait_s": emit - end, "last_stream": last[k]["stream"]}
    return out
