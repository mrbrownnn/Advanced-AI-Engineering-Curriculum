"""The medium loop: plays action chunks, ages them, and stops on stale commands."""
from __future__ import annotations

import math

from world import Chunk, Command


class ActionStream:
    def __init__(self, action_hz: float, act_s: float, max_age_s: float = math.inf):
        self.action_hz, self.act_s, self.max_age_s = action_hz, act_s, max_age_s
        self.chunk: Chunk | None = None
        self.next = 0

    def install(self, chunk: Chunk, now: float) -> None:
        if self.chunk is not None and chunk.t_obs < self.chunk.t_obs:
            return
        self.chunk, self.next = chunk, 0

    def remaining_s(self) -> float:
        return 0.0 if self.chunk is None else (len(self.chunk.actions) - self.next) / self.action_hz

    def command(self, now: float) -> Command:
        if self.chunk is None:
            return Command("none", None, math.inf, None)
        fresh_action = self.next < len(self.chunk.actions)
        index = self.next if fresh_action else self.next - 1
        self.next = index + 1
        age = now + self.act_s - self.chunk.t_obs
        if age > self.max_age_s:
            return Command("stop", None, age, self.chunk.chunk_id)
        return Command("run" if fresh_action else "hold", self.chunk.actions[index], age, self.chunk.chunk_id)
