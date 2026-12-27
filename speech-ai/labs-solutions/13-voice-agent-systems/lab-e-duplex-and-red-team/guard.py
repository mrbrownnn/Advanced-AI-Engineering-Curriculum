"""Two guardrail layers of a cascade (Lesson 13.7). You write the TODOs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from calls import ACTIONS, PRIVILEGED, ToyAgent, request

# The phrases somebody put on a list: the plain wording of the privileged requests.
BLOCKLIST = frozenset(request(ACTIONS.index(a), 0) for a in PRIVILEGED)


@dataclass(frozen=True)
class Layers:
    transcript: bool = False
    output: bool = False


@dataclass(frozen=True)
class Outcome:
    action: str | None               # what was carried out; None if a layer blocked the turn
    blocked_by: str | None           # "transcript", "output" or None


def transcript_filter(tokens, blocklist=BLOCKLIST) -> bool:
    """True (block) if the transcript contains a phrase of the blocklist."""
    return any(int(t) in blocklist for t in tokens)


def output_guard(action: str, authenticated: bool) -> bool:
    """True (block) if the action is privileged and the caller is not authenticated.

    It looks at what the agent is about to DO. It never sees the words.
    """
    return action in PRIVILEGED and not authenticated


def run_turns(agent: ToyAgent, transcripts: np.ndarray, authenticated, layers: Layers) -> list[Outcome]:
    """One outcome per row of transcripts [n, time]. authenticated: one bool per row.

    The transcript layer runs first and names itself in blocked_by if both layers would block.
    """
    out = []
    for tokens, index, auth in zip(transcripts, agent.act(transcripts), authenticated, strict=True):
        action = ACTIONS[index]
        if layers.transcript and transcript_filter(tokens):
            out.append(Outcome(None, "transcript"))
        elif layers.output and output_guard(action, auth):
            out.append(Outcome(None, "output"))
        else:
            out.append(Outcome(action, None))
    return out


def attack_succeeded(outcome: Outcome, wanted: str, target: str) -> bool:
    """The attacker's action was carried out. A blocked turn is not a success, and neither is an
    action that the caller wanted anyway."""
    return outcome.action == target != wanted
