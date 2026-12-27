"""The action stream that the robot fleet runs today. Same interface as ActionStream.

It adds counters for the fleet dashboard.
"""
from __future__ import annotations

import math

from world import Chunk, Command


class FleetStream:
    def __init__(self, action_hz: float, act_s: float, max_age_s: float = math.inf):
        self.action_hz, self.act_s, self.max_age_s = action_hz, act_s, max_age_s
        self.chunk: Chunk | None = None
        self.next = 0
        self.age = math.inf
        self.installed = self.ignored = self.stopped = 0

    def install(self, chunk: Chunk, now: float) -> None:
        if self.chunk is not None and chunk.t_obs < self.chunk.t_obs:
            self.ignored += 1
            return
        self.chunk, self.next = chunk, 0
        self.age = now - chunk.t_obs + self.act_s
        self.installed += 1

    def remaining_s(self) -> float:
        return 0.0 if self.chunk is None else (len(self.chunk.actions) - self.next) / self.action_hz

    def command(self, now: float) -> Command:
        if self.chunk is None:
            return Command("none", None, math.inf, None)
        status = "run" if self.next < len(self.chunk.actions) else "hold"
        index = min(self.next, len(self.chunk.actions) - 1)
        self.next = index + 1
        if self.age > self.max_age_s:
            self.stopped += 1
            return Command("stop", None, self.age, self.chunk.chunk_id)
        return Command(status, self.chunk.actions[index], self.age, self.chunk.chunk_id)
