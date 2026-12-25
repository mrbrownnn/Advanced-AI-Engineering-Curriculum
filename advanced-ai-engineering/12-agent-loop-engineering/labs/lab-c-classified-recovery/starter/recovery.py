"""Classified recovery and reflection (Lessons 12.3 to 12.5). Fill the bodies.

The world object is described in fixtures/recovery_world.py.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

from recovery_world import SECONDS, Feedback, Outcome  # noqa: F401


class Failure(enum.Enum):
    NONE = "none"
    VALIDATION = "validation"           # code invalid
    AUTHORIZATION = "authorization"     # code denied
    TRANSIENT = "transient"             # code unavailable
    RATE_LIMIT = "rate_limit"           # code rate_limited
    AMBIGUOUS = "ambiguous"             # code internal, or a code you do not know
    APPLICATION = "application"         # code conflict: deterministic
    SEMANTIC = "semantic"               # status ok, but feedback says the content is wrong
    UNKNOWN_EFFECT = "unknown_effect"
    UNAVAILABLE = "unavailable"         # code gone: the tool will not come back


class Move(enum.Enum):
    ACCEPT = "accept"
    RETRY = "retry"
    REPAIR = "repair"
    VERIFY = "verify"
    REPLAN = "replan"
    ALTERNATIVE = "alternative"
    ESCALATE = "escalate"               # a person must decide
    STOP = "stop"                       # end as failed


@dataclass(frozen=True)
class Context:
    """What the decision may depend on, besides the failure class."""
    attempts: int                       # calls made for this step with the current tool
    max_attempts: int = 4
    can_switch: bool = False            # an alternative tool exists and is not in use yet
    repaired: bool = False              # arguments were already rewritten for this step
    replanned: bool = False
    permanent: bool | None = None       # feedback's opinion, if any
    wait_s: float = 0.0                 # wait before a retry
    remaining_s: float = float("inf")   # root deadline minus now


@dataclass(frozen=True)
class Reflection:
    """A lesson that wants to enter state or memory (Lesson 12.4)."""
    claim: str
    source: str                         # self | external | oracle | "" if not known
    outcome: str                        # what happened in the episode it came from
    confidence: float
    evidence: str | None
    valid_from_s: float
    valid_until_s: float


def classify(outcome: Outcome, feedback: Feedback | None = None) -> Failure:
    """Name the failure. Effect certainty comes first: an unknown effect is
    UNKNOWN_EFFECT whatever the status or code says."""
    raise NotImplementedError("HINT: Lesson 12.3 failure table")


def retry_wait(outcome: Outcome, attempts: int) -> float:
    """Seconds to wait before the next attempt: the server's retry_after_s if it gave
    one, else 1, 2, 4, ... after attempts 1, 2, 3, ..."""
    raise NotImplementedError("HINT: a rate limit tells you when")


def decide(failure: Failure, ctx: Context) -> Move:
    """Choose the next move. Never called for a write whose effect was applied.

    NONE            ACCEPT
    UNKNOWN_EFFECT  VERIFY
    AUTHORIZATION   ESCALATE
    VALIDATION      REPAIR once per step, then STOP
    APPLICATION     REPLAN once per step, then STOP
    UNAVAILABLE     ALTERNATIVE if possible, else ESCALATE
    TRANSIENT, RATE_LIMIT, AMBIGUOUS, SEMANTIC:
        RETRY while a retry can still help, then ALTERNATIVE if possible, else STOP.
        A retry cannot help when attempts have reached the cap, when the wait plus one
        primary call (SECONDS["primary"]) does not fit remaining_s, or when `permanent`
        is True. AMBIGUOUS and SEMANTIC get at most 2 attempts per tool: nothing says
        that they will pass by themselves.
    """
    raise NotImplementedError("HINT: is the next action reducing uncertainty or merely repeating work?")


def run_recovery(world, source: str | None = None, max_attempts: int = 4) -> str:
    """Run every step and return "success", "failed" or "escalated".

    source None: no feedback. Otherwise ask world.feedback(source, ...) about every
    read that returned ok, and about every error with code "internal". Nothing else.

    VERIFY calls world.verify: "applied" finishes the step, "absent" allows a RETRY if
    decide(TRANSIENT, ...) still says so, "unknown" ends as escalated. RETRY waits first.
    ALTERNATIVE starts a new attempt count. REPAIR and REPLAN are followed by a new call.
    The world never tells you the truth: a result nobody questions is accepted.
    """
    raise NotImplementedError("HINT: call, classify, decide, act. One loop per step")


def admit_reflection(r: Reflection, now_s: float) -> str:
    """How may this reflection be stored? "reject" | "hypothesis" | "fact"

    reject: source, outcome or claim is empty, confidence is outside [0, 1], or now_s
    is outside [valid_from_s, valid_until_s).
    fact: it has evidence from outside the model, so the source is not "self".
    hypothesis: everything else, however confident it sounds.
    """
    raise NotImplementedError("HINT: a fluent explanation can preserve a wrong diagnosis")
