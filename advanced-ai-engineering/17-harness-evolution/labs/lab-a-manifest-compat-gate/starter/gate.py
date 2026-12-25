"""Request-validity and lifecycle checks, run before any behavior evaluation."""
from __future__ import annotations

import datetime as dt


def check_request(manifest: dict, catalog: dict, today: str) -> list[str]:
    """Violation codes for sending this manifest on `today` (ISO date). Empty = valid.

    Codes:
      "alias"            model id is a moving alias; check the other rules against
                         the snapshot it points to today
      "unknown_model"    model id is neither a snapshot nor an alias (return at once)
      "retired"          today is on or after the retirement date
      "param:<name>"     a parameter the target rejects is set to a non-default
                         value (setting it to the default is accepted)
      "capability:structured_output"
                         manifest has a schema and the target lacks the capability
    """
    raise NotImplementedError("HINT: resolve the model id first, then ask what the target refuses")


def compatibility_gate(old: dict, new: dict, catalog: dict, today: str,
                       horizon_days: int = 180) -> dict:
    """Decide whether `new` may go on to behavior evaluation.

    Returns {"pass": bool, "violations": [...], "forced_deadline": str | None}.
    "pass" is False when `new` has any violation. "forced_deadline" is the
    retirement date of the OLD model when it falls within horizon_days of today
    (or has passed): that change is forced, not elective.
    """
    raise NotImplementedError("HINT: validity is about the new target; the deadline is about the old one")
