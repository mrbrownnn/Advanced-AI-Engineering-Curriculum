"""A packet reorder buffer and an adaptive delay target (Lesson 11.7). Reference."""
from __future__ import annotations

from collections import deque


class ReorderBuffer:
    def __init__(self, capacity=16, prefetch=4):
        assert capacity & (capacity - 1) == 0, "capacity must be a power of 2"
        self.capacity, self.keep = capacity, max(prefetch - 1, 0)
        self.origin, self.held = None, set()

    def _release(self, keep):
        end = self.origin
        while end + 1 in self.held and end in self.held:      # end is complete once end + 1 is here
            end += 1
        out = list(range(self.origin, max(end - keep, self.origin)))
        self.held -= set(out)
        self.origin += len(out)
        return out

    def add(self, seq):
        if self.origin is None:
            self.origin = seq
        if seq < self.origin:
            return []
        out = []
        if seq - self.origin >= self.capacity:
            out = self._release(0)
            excess = seq - self.origin - self.capacity + 1
            if excess > 0:
                self.origin = min((s for s in self.held if s >= self.origin + excess), default=seq)
                self.held = {s for s in self.held if s >= self.origin}
        self.held.add(seq)
        return out + self._release(self.keep)


class AdaptiveTarget:
    def __init__(self, quantile=0.95, forget=0.98, bucket_s=0.02, window=100):
        self.quantile, self.forget, self.bucket_s = quantile, forget, bucket_s
        self.delays, self.histogram = deque(maxlen=window), {}

    def update(self, arrival_s, media_s):
        delay = arrival_s - media_s
        self.delays.append(delay)
        bucket = int((delay - min(self.delays)) / self.bucket_s + 1e-9)
        self.histogram = {b: w * self.forget for b, w in self.histogram.items()}
        self.histogram[bucket] = self.histogram.get(bucket, 0.0) + 1 - self.forget
        need, seen = self.quantile * sum(self.histogram.values()), 0.0
        for b in sorted(self.histogram):
            seen += self.histogram[b]
            if seen >= need - 1e-12:
                return (b + 1) * self.bucket_s
