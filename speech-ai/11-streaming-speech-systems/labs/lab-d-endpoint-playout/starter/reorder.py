"""A packet reorder buffer and an adaptive delay target (Lesson 11.7). You write the bodies.

ReorderBuffer follows the audio path that Lesson 11.7 describes for aiortc's `JitterBuffer`, for
the simple case of one packet per frame. Sequence-number wrap and the MAX_MISORDER reset are left out.
"""
from __future__ import annotations


class ReorderBuffer:
    """Frames are named by their sequence number.

    origin:   the next frame to release; the first packet ever added sets it
    complete: a frame is complete when its packet AND the next packet are here, because only a new
              timestamp shows that a frame has ended
    release:  complete frames leave in order, up to the first missing packet, and the last
              prefetch - 1 complete frames are kept back
    late:     a packet before origin is ignored
    overflow: a packet at origin + capacity or later first releases ALL complete frames. If it still
              does not fit, drop from the front as many positions as needed, then go on to the next
              packet that is held, which becomes origin (or the new packet, if none is held)
    """

    def __init__(self, capacity: int = 16, prefetch: int = 4):
        raise NotImplementedError("HINT: capacity counts packets and must be a power of 2 (assert it).")

    def add(self, seq: int) -> list[int]:
        """Add one packet. Returns the frames released now, in order."""
        raise NotImplementedError("HINT: write one helper that releases with a given number kept back.")


class AdaptiveTarget:
    """A much simplified stand-in for an adaptive jitter buffer such as NetEq.

    For each packet: delay = arrival - media time; relative delay = delay - smallest delay among the
    last `window` packets (this one included). Count it in a histogram with buckets of bucket_s, after multiplying
    all old weights by `forget`; the new packet has weight 1 - forget. The target is the upper edge
    of the first bucket at which the cumulative weight reaches quantile x total weight.
    """

    def __init__(self, quantile: float = 0.95, forget: float = 0.98, bucket_s: float = 0.02, window: int = 100):
        raise NotImplementedError("HINT: the state is a window of delays and a histogram.")

    def update(self, arrival_s: float, media_s: float) -> float:
        """Returns the new target delay in seconds."""
        raise NotImplementedError("HINT: subtracting the smallest delay removes the unknown clock offset.")
