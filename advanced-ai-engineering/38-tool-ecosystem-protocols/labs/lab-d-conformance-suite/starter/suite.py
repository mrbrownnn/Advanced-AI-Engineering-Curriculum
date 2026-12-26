"""Your conformance suite (Lesson 38.6). Fill the TODOs.

Each check takes `make_target`, a function returning a FRESH target, sends
requests, and returns Outcome(passed, observed). `observed` says what came back
on the wire. A check passes only if the target meets the requirement. Include a
positive control where "reject everything" would otherwise pass.

Requirement ids (R_relied) and what you expect:
  unknown_tool       a tool that does not exist -> JSON-RPC error, not a result
  invalid_args       wrong argument type -> result with isError true; the rejected
                     VALUE must not appear in target.logs
  duplicate_name     registering a name twice must not replace the first tool
  unknown_version    -> error -32022 with data.supported listing a usable version
  wrong_audience     a token for another resource -> 401
  insufficient_scope -> 403 insufficient_scope with scope and resource_metadata
  schema_lookup      with the lookup raising, a request whose header disagrees with
                     its argument must not be served

See fixtures/target.py for the target interface.
"""
from __future__ import annotations

from dataclasses import dataclass

RELIED = ("unknown_tool", "invalid_args", "duplicate_name", "unknown_version",
          "wrong_audience", "insufficient_scope", "schema_lookup")


@dataclass
class Outcome:
    passed: bool
    observed: str


def classify(response) -> str:
    """One of "http_401", "http_403", "protocol_error", "tool_error", "success".

    401 and 403 are read from the status; otherwise a body with "error" is a
    protocol error, and a result is a tool error when isError is true.
    """
    raise NotImplementedError("HINT: TODO: two kinds of failure that look alike in a log")


# id -> callable(make_target) -> Outcome. Add one entry for each id you test.
CHECKS: dict = {}


def run_suite(make_target) -> dict:
    """Run every check. A check that raises counts as failed, with the exception
    in `observed`. Returns {"outcomes": {id: Outcome}, "coverage": float,
    "conformant": bool}. coverage = |tested and relied| / |relied|.
    conformant is True only if at least one check ran and all passed."""
    raise NotImplementedError("HINT: TODO: what does a suite with no test for a requirement claim about it?")
