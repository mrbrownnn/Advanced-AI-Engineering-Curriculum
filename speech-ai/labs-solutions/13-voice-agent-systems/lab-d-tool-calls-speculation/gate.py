"""The speculation gate of Lesson 13.3. You write the methods."""
from __future__ import annotations

from dataclasses import dataclass

OPEN, HOLDING, DROPPING = "OPEN", "HOLDING", "DROPPING"


@dataclass(frozen=True)
class Frame:
    """kind: "start" and "end" enclose one response; "audio" is speech; "other" is anything else."""
    kind: str
    response: int
    uninterruptible: bool = False


class SpeculationGate:
    """Holds, releases or discards a response that started on a provisional end of turn.

    The LLM service promises two things. It sends "end" for every response for which it sent "start", also
    when the response is stopped. A response that is cancelled before its "start" sends nothing.
    """

    def __init__(self):
        self.state = OPEN
        self.speculating = False         # the current inference runs on an unconfirmed turn
        self.held: list[Frame] = []

    def begin_speculation(self) -> None:
        """Called when the speculative inference STARTS, before any of its frames exist."""
        self.speculating = True

    def push(self, frame: Frame) -> list[Frame]:
        """Take one frame, return the frames that may go out now.

        OPEN: pass it on, but a "start" while speculating is held and the state becomes HOLDING.
        HOLDING: hold everything, in arrival order.
        DROPPING: discard, except uninterruptible frames, which pass. "end" is discarded too and
        the state becomes OPEN.
        """
        if self.state == OPEN and self.speculating and frame.kind == "start":
            self.state = HOLDING
        if self.state == HOLDING:
            self.held.append(frame)
            return []
        if self.state == DROPPING:
            if frame.kind == "end":
                self.state = OPEN
            return [frame] if frame.uninterruptible else []
        return [frame]

    def confirm(self) -> list[Frame]:
        """The turn is confirmed: return all held frames in order. Later frames pass.

        It can come before the first frame. Then nothing of this response may be held later.
        """
        self.speculating, self.state = False, OPEN
        out, self.held = self.held, []
        return out

    def cancel(self) -> list[Frame]:
        """The guess was withdrawn. Return the held uninterruptible frames, discard the others.

        Then drop the rest of the response, unless there is no rest: its "end" was already
        held, or it never started. Without a speculation this does nothing.
        """
        if not self.speculating:
            return []
        out, ended = [f for f in self.held if f.uninterruptible], any(f.kind == "end" for f in self.held)
        self.state = DROPPING if self.state == HOLDING and not ended else OPEN
        self.speculating, self.held = False, []
        return out
