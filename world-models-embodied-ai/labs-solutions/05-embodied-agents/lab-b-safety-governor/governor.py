"""The safety governor: a small deterministic layer between any policy and the drive."""
from __future__ import annotations

import math
from dataclasses import dataclass

from arena import DT, Command, Scene, toward

CHECKS = frozenset({"finite", "age", "workspace", "path", "speed", "accel", "brake"})


@dataclass(frozen=True)
class Decision:
    velocity: tuple
    tracking: Command | None
    reasons: tuple


def segment_distance(a, b, point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    square = dx * dx + dy * dy
    if square == 0:
        return math.dist(a, point)
    t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / square
    t = max(0.0, min(1.0, t))
    return math.dist((a[0] + t * dx, a[1] + t * dy), point)


class Governor:
    def __init__(self, scene: Scene, checks=CHECKS):
        self.scene, self.checks = scene, frozenset(checks)
        self.active: Command | None = None

    def _inside(self, p) -> bool:
        return all(self.scene.low <= c <= self.scene.high for c in p)

    def _clear(self, a, b) -> bool:
        return segment_distance(a, b, self.scene.obstacle) >= self.scene.keepout

    def submit(self, cmd: Command, pos, now: float) -> str | None:
        s = self.scene
        if "finite" in self.checks and not (
                all(math.isfinite(x) for x in (*cmd.target, cmd.speed, cmd.stamp)) and cmd.speed >= 0):
            return "finite"
        if "age" in self.checks and not 0 <= now - cmd.stamp <= s.max_age:
            return "age"
        if "workspace" in self.checks and not self._inside(cmd.target):
            return "workspace"
        if "path" in self.checks and not self._clear(pos, cmd.target):
            return "path"
        self.active = cmd
        return None

    def step(self, pos, vel, now: float, person_distance: float = math.inf) -> Decision:
        s, reasons = self.scene, []
        if self.active is not None and "age" in self.checks and now - self.active.stamp > s.max_age:
            self.active = None
            reasons.append("age")
        tracking, want = self.active, (0.0, 0.0)
        if person_distance <= s.person_range:
            tracking = None
            reasons.append("person")
        if tracking is not None:
            want = toward(pos, tracking.target, tracking.speed, s.a_max)

        size = math.hypot(*want)
        if "speed" in self.checks and size > s.v_max:
            want = (want[0] * s.v_max / size, want[1] * s.v_max / size)
            reasons.append("speed")

        dx, dy = want[0] - vel[0], want[1] - vel[1]
        change, most = math.hypot(dx, dy), s.a_max * DT
        if "accel" in self.checks and change > most:
            want = (vel[0] + dx * most / change, vel[1] + dy * most / change)
            reasons.append("accel")

        if "brake" in self.checks and not self._can_stop(pos, want):
            size = math.hypot(*vel)
            keep = max(0.0, size - most) / size if size else 0.0
            want = (vel[0] * keep, vel[1] * keep)
            reasons.append("brake")
        return Decision(want, tracking, tuple(reasons))

    def _can_stop(self, pos, v) -> bool:
        """Drive at v for one period, then brake in a straight line: is that whole path allowed?"""
        reach = DT + math.hypot(*v) / (2 * self.scene.a_max)
        end = (pos[0] + v[0] * reach, pos[1] + v[1] * reach)
        return self._inside(end) and self._clear(pos, end)
