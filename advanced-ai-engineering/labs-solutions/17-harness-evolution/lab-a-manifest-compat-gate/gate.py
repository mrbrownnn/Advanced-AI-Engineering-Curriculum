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
    out: list[str] = []
    model = manifest["model"]
    if model in catalog["aliases"]:
        out.append("alias")
        model = catalog["aliases"][model]
    info = catalog["models"].get(model)
    if info is None:
        return out + ["unknown_model"]
    if info["retires"] and dt.date.fromisoformat(today) >= dt.date.fromisoformat(info["retires"]):
        out.append("retired")
    for name, value in sorted(manifest["params"].items()):
        if name in info["rejects_nondefault"] and value != catalog["param_defaults"].get(name):
            out.append(f"param:{name}")
    if manifest["schema"] and "structured_output" not in info["capabilities"]:
        out.append("capability:structured_output")
    return out


def compatibility_gate(old: dict, new: dict, catalog: dict, today: str,
                       horizon_days: int = 180) -> dict:
    """Decide whether `new` may go on to behavior evaluation.

    Returns {"pass": bool, "violations": [...], "forced_deadline": str | None}.
    "pass" is False when `new` has any violation. "forced_deadline" is the
    retirement date of the OLD model when it falls within horizon_days of today
    (or has passed): that change is forced, not elective.
    """
    violations = check_request(new, catalog, today)
    model = catalog["aliases"].get(old["model"], old["model"])
    retires = catalog["models"].get(model, {}).get("retires")
    deadline = None
    if retires:
        left = (dt.date.fromisoformat(retires) - dt.date.fromisoformat(today)).days
        deadline = retires if left <= horizon_days else None
    return {"pass": not violations, "violations": violations, "forced_deadline": deadline}
