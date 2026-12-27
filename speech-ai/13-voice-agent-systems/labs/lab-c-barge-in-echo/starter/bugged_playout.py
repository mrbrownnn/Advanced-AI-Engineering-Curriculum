"""The playout client: it plays a reply, stops, goes on, and reports how much was played.

Used by session.py. Times are ms on the session clock; positions are ms inside the reply.
"""
from __future__ import annotations

import numpy as np
from scene import FRAME, FRAME_MS, RATE


class Playout:
    def __init__(self, audio: np.ndarray, now: float, buffer_ms: float, flush: bool):
        self.audio, self.buffer_ms, self.flush = audio, buffer_ms, flush
        self.started = now                           # the first sample left at this time
        self.cursor = 0                              # next sample to play
        self.playing = True
        self.stops_at: float | None = None           # a stop that is still draining the buffer

    @property
    def finished(self) -> bool:
        return self.cursor >= len(self.audio)

    def stop(self, now: float) -> None:
        """The stop signal reached the client. Without a flush, buffered audio still plays."""
        self.stops_at = now + (0 if self.flush else self.buffer_ms)

    def go_on(self, now: float) -> None:
        """Play the rest of the reply from where it stopped."""
        self.playing, self.stops_at = True, None

    def next_frame(self, now: float) -> np.ndarray:
        """The FRAME samples that leave the loudspeaker in the frame starting at now."""
        if self.playing and self.stops_at is not None and now >= self.stops_at:
            self.playing, self.stops_at = False, None
        if not self.playing or self.finished:
            return np.zeros(FRAME)
        out = self.audio[self.cursor:self.cursor + FRAME]
        self.cursor += FRAME
        return np.pad(out, (0, FRAME - len(out)))

    def played_ms(self, now: float) -> float:
        """How much of the reply the user has heard by now."""
        return min(now - self.started, len(self.audio) * 1000 / RATE)
