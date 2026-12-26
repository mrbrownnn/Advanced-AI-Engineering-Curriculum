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
    raise NotImplementedError("HINT: count the encoding layers")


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
    raise NotImplementedError("HINT: each stage reads one more input than the one above")


def repair(text: str) -> str:
    """Syntax-only repair of model output. Never changes a value.

    Allowed: cut prose or code fences before the first "{" and after the last "}";
    remove a comma that directly precedes "}" or "]" (outside strings).
    Anything else is returned as it is.
    """
    raise NotImplementedError("HINT: a repair that changes a value is a new answer, not a repair")
