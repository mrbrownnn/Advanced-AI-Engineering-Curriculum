"""Observation envelopes (Lessons 12.2 and 12.5). Fill the bodies."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field, replace  # noqa: F401

from contracts import EffectClass, ToolContract  # noqa: F401
from toolserver import ConnectError, Raw, ResponseTimeout, intent  # noqa: F401


class ErrorClass(enum.Enum):
    NONE = "none"
    SCHEMA = "schema"                 # rejected by us
    POLICY = "policy"                 # rejected by us
    PRECONDITION = "precondition"     # rejected by us
    PERMISSION = "permission"         # 403
    APPLICATION = "application"       # 422
    RATE_LIMIT = "rate_limit"         # 429
    TRANSIENT = "transient"           # 503, or the connection failed
    SERVER = "server"                 # 500 and any other status
    TIMEOUT = "timeout"
    CORRUPT = "corrupt"               # 200, but the body does not satisfy the contract
    TRUNCATED = "truncated"
    STALE = "stale"                   # a read older than max_age_s


class Effect(enum.Enum):
    NONE = "none"                     # read-only tool
    ABSENT = "absent"                 # evidence says nothing was changed
    UNKNOWN = "unknown"               # sent, and no evidence either way
    REPORTED = "reported"             # the tool says it worked; nobody has checked
    APPLIED = "applied"               # an independent read-back shows exactly the intended effect
    MISMATCH = "mismatch"             # a read-back shows a different or a repeated effect


@dataclass(frozen=True)
class Envelope:
    call_id: str
    tool: str
    version: str
    args: dict
    intent_hash: str
    caller: str
    authorized: bool                  # V_schema and V_policy and V_pre all held
    dispatched: bool                  # a request may have reached the server
    t_start_s: float                  # just before sending (or at rejection)
    t_end_s: float
    raw: Raw | None = None            # exactly what arrived, kept even if it cannot be parsed
    parsed: dict | None = None        # the "result" object; None unless it satisfies the contract
    error: ErrorClass = ErrorClass.NONE
    detail: str = ""
    effect: Effect = Effect.NONE
    truncated: bool = False
    retry_after_s: float | None = None
    evidence: tuple[dict, ...] = ()   # read-back answers, oldest first


def observe(contract: ToolContract, base: Envelope, outcome: Raw | Exception, now_s: float) -> Envelope:
    """Turn what came back from one dispatched call into an envelope.

    base: envelope with identity, arguments and t_start_s filled in.
    outcome: the Raw response, or the ConnectError / ResponseTimeout that was raised.

    Set: dispatched, t_end_s, raw, parsed, error, detail, effect, truncated, retry_after_s.
    - A 200 body must be a JSON object with a "result" object that has every contract
      result field with the right type; otherwise CORRUPT. "truncated": true gives
      TRUNCATED, even if fields are missing. A read-only result whose as_of_s is older
      than max_age_s is STALE. `parsed` is set only when error is NONE.
    - effect is NONE for read-only tools. For writes choose between ABSENT, UNKNOWN and
      REPORTED from what the outcome proves, using the server's documented behaviour.
      A response alone never gives APPLIED.
    """
    raise NotImplementedError("HINT: for each outcome ask: could the write have happened?")


def apply_read_back(contract: ToolContract, env: Envelope, answer: dict) -> Envelope:
    """Use one read-back answer to settle the effect of a write. Always append the
    answer to `evidence`.

    - One recorded effect with this envelope's intent (toolserver.intent): APPLIED.
    - One with a different intent, or more than one effect: MISMATCH.
    - Nothing found: ABSENT only if the answer is late enough to be complete for this
      call, which is settle_s after t_end_s. Otherwise leave the effect as it was.
    Read-only envelopes keep effect NONE.
    """
    raise NotImplementedError("HINT: 'not found yet' and 'not there' are different facts")


def may_retry(contract: ToolContract, env: Envelope) -> bool:
    """May the same call be sent again, unchanged, now?

    Never for errors that an identical request will hit again (SCHEMA, POLICY,
    PRECONDITION, PERMISSION, APPLICATION) and never after success.
    A read may be repeated for any other error. A write may be repeated only when its
    effect is known to be absent. This holds for idempotent writes too: verify first.
    """
    raise NotImplementedError("HINT: Lesson 12.3 failure table; error class and effect certainty both matter")


def may_claim_success(contract: ToolContract, env: Envelope) -> bool:
    """claim success iff A(c,o,v) and P(e) (Lesson 12.5). For a read, P(e) is a valid,
    complete, fresh result."""
    raise NotImplementedError("HINT: a receipt is the tool talking about itself")
