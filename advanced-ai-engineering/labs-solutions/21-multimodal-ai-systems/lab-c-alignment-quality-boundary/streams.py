"""Synthetic audio and video streams with independent clocks (given, do not edit).

Each item carries what a receiver sees: stream, rtp (32-bit ticks), arrival_s. It also
carries true_s, the real sampling instant, for grading your mapping only.
"""
from __future__ import annotations

import random

AUDIO_HZ = 48_000
VIDEO_HZ = 90_000


def make_streams(seconds: float = 10.0, seed: int = 0, wrap: bool = False,
                 video_sr_offset_ms: float = 0.0, video_rate_error: float = 0.0,
                 audio_delay_ms: float = 50.0, video_delay_ms: float = 180.0,
                 jitter_ms: float = 30.0, start_s: float = 100.0) -> dict:
    """Faults: wrap (timestamps pass 2**32 mid-stream), video_sr_offset_ms (the video
    sender's reference clock is off), video_rate_error (fraction; after the midpoint the
    camera clock runs this much fast)."""
    rng = random.Random(seed)
    half = start_s + seconds / 2
    items, reports = [], {}
    for stream, hz, period, delay in (("audio", AUDIO_HZ, 0.02, audio_delay_ms),
                                      ("video", VIDEO_HZ, 1 / 30, video_delay_ms)):
        base = (2**32 - int(seconds / 2 * hz)) if wrap else rng.randrange(2**31)

        def ticks(t, hz=hz, base=base, stream=stream):
            extra = video_rate_error * max(0.0, t - half) if stream == "video" else 0.0
            return (base + int(round((t - start_s + extra) * hz))) % 2**32

        offset = video_sr_offset_ms / 1000 if stream == "video" else 0.0
        reports[stream] = [(ticks(t), t + offset) for t in (start_s, start_s + seconds * 0.6,
                                                           start_s + seconds * 0.9)]
        for k in range(int(seconds / period)):
            t = start_s + k * period
            items.append({"stream": stream, "rtp": ticks(t), "true_s": t,
                          "arrival_s": t + delay / 1000 + rng.uniform(0, jitter_ms) / 1000})
    return {"items": items, "sender_reports": reports, "rates": {"audio": AUDIO_HZ, "video": VIDEO_HZ},
            "origin_s": start_s}
