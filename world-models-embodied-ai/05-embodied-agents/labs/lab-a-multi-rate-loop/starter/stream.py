"""The medium loop: plays action chunks, ages them, and stops on stale commands.

You write the TODOs. `world.py` defines Chunk and Command.
"""
from __future__ import annotations

import math

from world import Chunk, Command


class ActionStream:
    """One call to command() per action period. All times are seconds on one clock.

    action_hz   action rate
    act_s       delay between command() and the actuator applying the result
    max_age_s   watchdog limit on command age; inf disables it
    """

    def __init__(self, action_hz: float, act_s: float, max_age_s: float = math.inf):
        self.action_hz, self.act_s, self.max_age_s = action_hz, act_s, max_age_s

    def install(self, chunk: Chunk, now: float) -> None:
        """A finished inference arrives at time `now`.

        The new chunk replaces whatever is left of the old one and starts at its first
        action. Ignore a chunk whose observation is older than the current chunk's.
        """
        raise NotImplementedError("HINT: arrival order and observation order can differ. Which one matters?")

    def remaining_s(self) -> float:
        """Seconds of unplayed actions. 0 before the first chunk."""
        raise NotImplementedError("HINT: unplayed actions divided by the action rate.")

    def command(self, now: float) -> Command:
        """The command for this action period. Uses up one action if one is left.

        "none"  no chunk has arrived yet: setpoint None, age inf, chunk_id None
        "run"   the next unplayed action
        "hold"  the chunk is used up: repeat its last setpoint, which keeps getting older
        "stop"  the command would be applied older than max_age_s: setpoint None.
                An action is still used up, so that the next inference gets requested.
        age_s is always the age at the moment of application, also for "hold" and "stop".
        """
        raise NotImplementedError("HINT: which two timestamps define command age in Lesson WM5.1?")
