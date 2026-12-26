"""The queue between a staged snapshot and a durable checkpoint (Lesson 26.6). You write the TODOs."""
from __future__ import annotations

import math


class UploadQueue:
    """Snapshots wait in host memory and are uploaded one at a time, oldest first.

    seconds: time of one upload. max_in_flight: most snapshots that may be staged or uploading at
    once. fails(i): True if the i-th submitted snapshot (from 0) is lost during its upload. That
    is noticed only at the end of the upload, and it is not retried.

    Calls arrive in time order. `now` is in seconds, `progress` is the useful work in a snapshot.
    An upload that ends exactly at `now` has ended.
    """

    def __init__(self, seconds: float, max_in_flight: float = math.inf, fails=lambda i: False):
        self.seconds, self.max_in_flight, self.fails = seconds, max_in_flight, fails
        self.count = 0                                  # snapshots submitted so far
        self.waiting: list[tuple[float, float, bool]] = []   # (finish time, progress, will it be good), oldest first
        self.durable = 0.0

    def _advance(self, now: float) -> None:
        """Move every upload that has ended by `now` out of the queue."""
        while self.waiting and self.waiting[0][0] <= now:
            _, progress, good = self.waiting.pop(0)
            if good:
                self.durable = progress

    def submit(self, progress: float, now: float) -> bool:
        """Stage a snapshot. Return False, and change nothing, if the queue is full."""
        self._advance(now)
        if len(self.waiting) >= self.max_in_flight:
            return False
        start = self.waiting[-1][0] if self.waiting else now
        self.waiting.append((start + self.seconds, progress, not self.fails(self.count)))
        self.count += 1
        return True

    def depth(self, now: float) -> int:
        """Snapshots staged or uploading."""
        self._advance(now)
        return len(self.waiting)

    def next_finish(self, now: float) -> float:
        """When the current upload ends, or math.inf if nothing is uploading."""
        self._advance(now)
        return self.waiting[0][0] if self.waiting else math.inf

    def restore_point(self, now: float) -> float:
        """Progress of the newest snapshot that would survive a crash at `now`. 0.0 if none."""
        self._advance(now)
        return self.durable

    def crash(self, now: float) -> None:
        """The host dies at `now`. What was only staged, or half uploaded, is gone."""
        self._advance(now)
        self.waiting.clear()
