"""Who may run a tool, and when (Lesson 13.5). You write the handlers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    eager: bool = True               # start the LLM on a provisional end of turn
    tools: str = "cancel"            # "preemptive", "cancel" or "confirmed", see on_tool_call
    mute: bool = False               # ignore the user while a tool runs (done by the simulator)
    filler: bool = False             # say "Let me check on that." on every confirmed turn


class TurnController:
    """Each handler returns a list of commands, which sim.py carries out in order:

    "infer_early"  start an inference on the provisional transcript
    "infer"        start an inference on the confirmed transcript
    "confirm"      the running or finished early inference now belongs to a confirmed turn;
                   its held reply is released
    "drop"         stop the current inference and discard its reply
    "run_tool"     run the tool with the arguments of the current inference
    "cancel_tool"  stop the running tool; this undoes nothing that has already happened
    "filler"       play the filler sentence
    """

    def __init__(self, policy: Policy):
        self.policy = policy
        self.early = False               # an early inference is alive and not confirmed
        self.held_call = False           # it wants a tool and is waiting for the confirmation
        self.active = False              # some work for this turn is alive
        self.tool_running = False

    def on_eager(self) -> list[str]:
        """The detector guesses that the user is done."""
        raise NotImplementedError("HINT: remember that this inference is early.")

    def on_tool_call(self) -> list[str]:
        """The current inference has produced a complete tool call. The tool books something.

        On a confirmed turn: run it. On an early inference it depends on policy.tools:
        "preemptive"  run it now
        "cancel"      stop the inference; the confirmed turn starts again (pipecat's rule)
        "confirmed"   keep the call, and run it only when the turn is confirmed
        """
        raise NotImplementedError("HINT: is the inference still early? Then the policy decides.")

    def on_tool_done(self) -> list[str]:
        """The tool returned. The simulator starts the second LLM pass by itself."""
        raise NotImplementedError("HINT: a tool that has returned is not running.")

    def on_confirmed(self) -> list[str]:
        """The turn has ended for certain. Filler first, if the policy has one.

        Use the early inference if one is alive, with its waiting tool call if there is one.
        Otherwise start a new inference.
        """
        raise NotImplementedError("HINT: three cases: an early inference with a waiting call, one without, and none.")

    def on_user_back(self) -> list[str]:
        """The user speaks again. Whatever is alive was made for a transcript that is now old.

        "drop" if any work for the old transcript is alive or its reply may still play, then
        "cancel_tool" if a tool is running. The same after a confirmed turn.
        """
        raise NotImplementedError("HINT: list what is alive, then forget all of it.")
