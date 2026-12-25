"""Simulated clock shared by the Module 12 labs. Nothing here sleeps."""
from __future__ import annotations


class SimClock:
    def __init__(self, now_s: float = 0.0):
        self.now_s = float(now_s)

    def now(self) -> float:
        return self.now_s

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("time cannot go backwards")
        self.now_s += seconds
