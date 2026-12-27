"""Actuator channel for a second simulator: command in, motor force out.

The controller calls command() once per control period. The physics loop then calls
tick() once per physics step and applies the force it returns. The channel adds the
latency drawn by the randomizer and the motor's force limit.
"""
from __future__ import annotations

from collections import deque


class ActuatorChannel:
    def __init__(self, delay_periods: int, control_period: float, substeps: int, force_limit: float):
        self.delay_periods, self.control_period = delay_periods, control_period
        self.substeps, self.force_limit = substeps, force_limit
        self.reset()

    def reset(self) -> None:
        """Start of an episode: no force until the first command gets through."""
        self._latest = 0.0
        self._line = deque([0.0] * self.delay_periods)

    def command(self, force: float) -> None:
        """New policy output, held until the next call."""
        self._latest = max(-self.force_limit, min(self.force_limit, force))

    def tick(self) -> float:
        """Force on the block during the next physics step, in N."""
        self._line.append(self._latest)
        return self._line.popleft()

    def report(self) -> dict:
        """Settings written to the run log."""
        return {"delay_periods": self.delay_periods,
                "delay_ms": 1e3 * self.delay_periods * self.control_period,
                "physics_dt_ms": 1e3 * self.control_period / self.substeps,
                "force_limit": self.force_limit}
