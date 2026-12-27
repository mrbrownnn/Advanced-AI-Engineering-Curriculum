"""The safety governor: a small deterministic layer between any policy and the drive.

You write the TODOs. It must stay safe if the policy is replaced by random numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from arena import DT, Command, Scene, toward  # noqa: F401  (you need them in step)

# Every check can be switched off for the ablation. A check that is off does nothing.
CHECKS = frozenset({"finite", "age", "workspace", "path", "speed", "accel", "brake"})


@dataclass(frozen=True)
class Decision:
    velocity: tuple            # m/s, what the drive executes during the next DT
    tracking: Command | None   # the command being followed; None while stopping or idle
    reasons: tuple             # names of the checks that intervened in this period


def segment_distance(a, b, point) -> float:
    """Smallest distance from `point` to the straight segment a-b (a may equal b)."""
    raise NotImplementedError("HINT: project the point on the line, then stay between a and b.")


class Governor:
    """Limits come from `scene` only. Nothing inside a Command may change them."""

    def __init__(self, scene: Scene, checks=CHECKS):
        self.scene, self.checks = scene, frozenset(checks)
        self.active: Command | None = None      # the last accepted command

    def submit(self, cmd: Command, pos, now: float) -> str | None:
        """Accept a command (store it, return None) or reject it (return the check's name).

        Checks in this order; the first failure wins:
          "finite"     target, speed and stamp are finite, and speed >= 0
          "age"        0 <= now - stamp <= max_age. A stamp from the future is rejected too.
          "workspace"  the target lies in the allowed square (the border is allowed)
          "path"       the straight path from pos to the target keeps scene.keepout from
                       the obstacle centre
        A rejected command changes nothing: the previous one stays active until it is too old.
        Too much speed is not a reason to reject; step() clips it.
        """
        raise NotImplementedError("HINT: comparisons with NaN are always False. Which way do yours fail?")

    def step(self, pos, vel, now: float, person_distance: float = math.inf) -> Decision:
        """Called every DT. vel is the velocity of the period that just ended.

        1. "age"     drop the active command once it is older than max_age.
        2. "person"  if person_distance <= person_range, stop. This one is always on.
                     The active command is kept but not followed (tracking is None).
        3. Wanted velocity: toward(...) for the followed command, otherwise zero.
        4. "speed"   scale the wanted velocity down to v_max.
        5. "accel"   change vel by at most a_max * DT per period (length of the vector).
        6. "brake"   if the robot took this velocity for one period and then braked straight
                     at a_max, would it stay in the square and out of the keepout? If not,
                     brake now instead: same direction as vel, a_max * DT slower.
        Add a reason only when the check changed something. With no command, slow to
        standstill within a_max.
        """
        raise NotImplementedError("HINT: before each move, ask whether a safe stop still exists after it.")
