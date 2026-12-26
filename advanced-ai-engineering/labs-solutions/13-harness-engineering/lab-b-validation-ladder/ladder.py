"""The validation ladder: parse, schema, invariant, evidence, authority, effect."""
from __future__ import annotations

import json
import re

import schema as js

STAGES = ("parse", "schema", "invariant", "evidence", "authority", "effect")


class LayerError(ValueError):
    """The envelope does not carry a JSON document in a string field (harness error)."""


def decode_envelope(text: str, field: str = "arguments") -> str:
    """Remove exactly one encoding layer: parse the envelope, return the string value.

    Raise LayerError if the envelope is not an object with a string at `field`.
    """
    try:
        value = json.loads(text)[field]
    except (ValueError, KeyError, TypeError) as exc:
        raise LayerError(str(exc)) from exc
    if not isinstance(value, str):
        raise LayerError(f"{field} is not a string")
    return value


def _reject_constant(name):
    raise ValueError(f"{name} is not JSON")


def run_ladder(text: str, schema: dict, *, invariant, evidence, authority, effect=None) -> dict:
    """Return {"stages": {stage: "pass"|"fail"|"not_evaluated"}, "first_failure": stage|None,
    "value": parsed or None, "errors": [str]}.

    - parse: standard JSON (NaN and Infinity are not JSON).
    - schema: schema.validate with format as annotation. An unsupported keyword fails
      this stage with the keyword named in errors: it never passes.
    - If parse or schema fails, later stages are not evaluated.
    - invariant, evidence, authority are each evaluated on the value; each callable
      returns True, False or None (None means not_evaluated).
    - effect(obj) observes the outside world after execution. Call it only when no
      earlier stage failed, because nothing is dispatched otherwise.
    """
    stages = dict.fromkeys(STAGES, "not_evaluated")
    out = {"stages": stages, "first_failure": None, "value": None, "errors": []}

    def done():
        out["first_failure"] = next((s for s in STAGES if stages[s] == "fail"), None)
        return out

    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        stages["parse"] = "fail"
        out["errors"].append(str(exc))
        return done()
    stages["parse"], out["value"] = "pass", value
    try:
        errors = js.validate(value, schema)
    except js.UnsupportedKeyword as exc:
        errors = [f"unsupported keyword: {exc}"]
    out["errors"] += errors
    stages["schema"] = "fail" if errors else "pass"
    if errors:
        return done()
    name = {True: "pass", False: "fail", None: "not_evaluated"}
    for stage, check in (("invariant", invariant), ("evidence", evidence), ("authority", authority)):
        stages[stage] = name[check(value)]
    if effect is not None and "fail" not in stages.values():
        stages["effect"] = name[effect(value)]
    return done()


_STRING = r'"(?:\\.|[^"\\])*"'


def repair(text: str) -> str:
    """Syntax-only repair of model output. Never changes a value.

    Allowed: cut prose or code fences before the first "{" and after the last "}";
    remove a comma that directly precedes "}" or "]" (outside strings).
    Anything else is returned as it is.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return text
    body = text[start: end + 1]
    return re.sub(rf"({_STRING})|,(\s*[}}\]])", lambda m: m.group(1) or m.group(2), body)
