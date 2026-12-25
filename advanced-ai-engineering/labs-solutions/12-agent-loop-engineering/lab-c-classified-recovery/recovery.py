"""Classified recovery and reflection (Lessons 12.3 to 12.5).

The world object is described in fixtures/recovery_world.py.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, replace

from recovery_world import SECONDS, Feedback, Outcome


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
    if outcome.effect == "unknown":
        return Failure.UNKNOWN_EFFECT
    if outcome.status == "ok":
        return Failure.SEMANTIC if feedback is not None and feedback.suspect else Failure.NONE
    return {"invalid": Failure.VALIDATION, "denied": Failure.AUTHORIZATION, "unavailable": Failure.TRANSIENT,
            "rate_limited": Failure.RATE_LIMIT, "conflict": Failure.APPLICATION,
            "gone": Failure.UNAVAILABLE}.get(outcome.code, Failure.AMBIGUOUS)


def retry_wait(outcome: Outcome, attempts: int) -> float:
    """Seconds to wait before the next attempt: the server's retry_after_s if it gave
    one, else 1, 2, 4, ... after attempts 1, 2, 3, ..."""
    return outcome.retry_after_s if outcome.retry_after_s is not None else 2.0 ** (attempts - 1)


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
    if failure is Failure.NONE:
        return Move.ACCEPT
    if failure is Failure.UNKNOWN_EFFECT:
        return Move.VERIFY
    if failure is Failure.AUTHORIZATION:
        return Move.ESCALATE
    if failure is Failure.VALIDATION:
        return Move.STOP if ctx.repaired else Move.REPAIR
    if failure is Failure.APPLICATION:
        return Move.STOP if ctx.replanned else Move.REPLAN
    if failure is Failure.UNAVAILABLE:
        return Move.ALTERNATIVE if ctx.can_switch else Move.ESCALATE
    cap = ctx.max_attempts
    if failure in (Failure.AMBIGUOUS, Failure.SEMANTIC):
        cap = min(cap, 2)
    if ctx.attempts < cap and not ctx.permanent and ctx.wait_s + SECONDS["primary"] <= ctx.remaining_s:
        return Move.RETRY
    return Move.ALTERNATIVE if ctx.can_switch else Move.STOP


def run_recovery(world, source: str | None = None, max_attempts: int = 4) -> str:
    """Run every step and return "success", "failed" or "escalated".

    source None: no feedback. Otherwise ask world.feedback(source, ...) about every
    read that returned ok, and about every error with code "internal". Nothing else.

    VERIFY calls world.verify: "applied" finishes the step, "absent" allows a RETRY if
    decide(TRANSIENT, ...) still says so, "unknown" ends as escalated. RETRY waits first.
    ALTERNATIVE starts a new attempt count. REPAIR and REPLAN are followed by a new call.
    The world never tells you the truth: a result nobody questions is accepted.
    """
    for step in world.steps:
        tool, attempts, repaired, replanned = "primary", 0, False, False
        while True:
            outcome = world.call(step, tool)
            attempts += 1
            questionable = (outcome.status == "ok" and not world.is_write(step)) or outcome.code == "internal"
            fb = world.feedback(source, step, outcome) if source and questionable else None
            ctx = Context(attempts, max_attempts,
                          can_switch=world.has_alternative and tool == "primary" and not world.is_write(step),
                          repaired=repaired, replanned=replanned, permanent=fb.permanent if fb else None,
                          wait_s=retry_wait(outcome, attempts), remaining_s=world.deadline_s - world.clock.now())
            move = decide(classify(outcome, fb), ctx)
            if move is Move.VERIFY:
                seen = world.verify(step)
                if seen == "applied":
                    break
                if seen != "absent":
                    return "escalated"
                ctx = replace(ctx, remaining_s=world.deadline_s - world.clock.now())
                move = decide(Failure.TRANSIENT, ctx)
            if move is Move.ACCEPT:
                break
            if move is Move.RETRY:
                world.clock.advance(ctx.wait_s)
            elif move is Move.REPAIR:
                world.repair(step)
                repaired = True
            elif move is Move.REPLAN:
                world.replan(step)
                replanned = True
            elif move is Move.ALTERNATIVE:
                tool, attempts = "alternative", 0
            else:
                return "escalated" if move is Move.ESCALATE else "failed"
    return "success"


def admit_reflection(r: Reflection, now_s: float) -> str:
    """How may this reflection be stored? "reject" | "hypothesis" | "fact"

    reject: source, outcome or claim is empty, confidence is outside [0, 1], or now_s
    is outside [valid_from_s, valid_until_s).
    fact: it has evidence from outside the model, so the source is not "self".
    hypothesis: everything else, however confident it sounds.
    """
    if not (r.source and r.outcome and r.claim) or not 0.0 <= r.confidence <= 1.0:
        return "reject"
    if not r.valid_from_s <= now_s < r.valid_until_s:
        return "reject"
    return "fact" if r.evidence and r.source != "self" else "hypothesis"
