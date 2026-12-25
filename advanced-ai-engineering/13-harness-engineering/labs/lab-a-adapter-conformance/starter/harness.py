"""Canonical request, two adapters, capability probes and the dispatch rule.

Wire formats are documented in providers.py. Capability names are in contracts.py.
"""
from __future__ import annotations

import dataclasses
import json

import contracts as c

def build_request(spec: dict) -> c.CanonicalRequest:
    """Turn an application dict into a CanonicalRequest.

    Keys are the CanonicalRequest field names. messages is a list of {role, text};
    tools is a list of {name, schema}. Raise c.ContractError for: an unknown key at any
    level of spec, messages or tools; a missing task_id, prompt_version, messages,
    max_output_tokens or temperature (no silent defaults for these); an unknown role;
    empty messages; max_output_tokens < 1; forced_tool that names no tool;
    strict_schema without output_schema. Message text is kept byte for byte.
    """
    raise NotImplementedError("HINT: what would a typo in a field name do if you ignored it?")


def required_capabilities(req: c.CanonicalRequest) -> set:
    """C_req: capabilities whose absence would change this request's contract.

    A system message needs SYSTEM_ROLE; forced_tool, strict_schema, stop, seed and
    require_usage need their capability. Every request needs OUTPUT_LIMIT. A history
    of more than 40 whitespace words (all messages together) needs CONTEXT.
    """
    raise NotImplementedError("HINT: ask of each field: if the target ignored it, would the contract change?")


class AlphaAdapter:
    target = "alpha"
    version = "alpha-adapter-1"

    def compile(self, req: c.CanonicalRequest) -> c.EffectiveRequest:
        """Translate to alpha's wire format. System text goes in `system`.

        Optional features that the request does not use must be absent from the body.
        """
        raise NotImplementedError("HINT: meaning first, then the wire names in providers.py")

    def normalize(self, status: int, body: bytes, req: c.CanonicalRequest) -> c.NormalizedResponse:
        """Map an alpha response to the stable type. Keep the raw bytes.

        HTTP errors become kind="error" with error_class=error.type. A refusal is
        kind="refusal" (reason in text). Function arguments are a JSON string.
        stop_reason maps to "end", "stop", "length", "tool". Unreported usage stays None.
        """
        raise NotImplementedError("HINT: never invent a value the raw bytes do not contain")


class BetaAdapter:
    target = "beta"
    version = "beta-adapter-1"

    def compile(self, req: c.CanonicalRequest) -> c.EffectiveRequest:
        """Translate to beta's wire format.

        beta ignores `sys` turns, so put the system text before the first user turn
        (followed by a blank line). beta has no dependable stop field: emulate stop in
        normalize() and declare c.STOP in `emulations`. Still send forced tool choice,
        strict schema and seed when requested: probes decide whether they work.
        """
        raise NotImplementedError("HINT: which alpha features does beta silently ignore?")

    def normalize(self, status: int, body: bytes, req: c.CanonicalRequest) -> c.NormalizedResponse:
        """Map a beta response to the stable type. Keep the raw bytes.

        A `problem` body is an error even with HTTP 200. `declined` is a refusal, not
        empty text. args is already an object. meter.total fills total_tokens only.
        Apply the emulated stop here: cut at the earliest stop string, set
        finish_reason="stop" and emulated=(c.STOP,) only if something was cut.
        """
        raise NotImplementedError("HINT: HTTP 200 is a transport fact, not an outcome")


def call(adapter, server, req: c.CanonicalRequest) -> c.NormalizedResponse:
    """One attempt: compile, send the exact bytes, normalize."""
    status, body = server.send(adapter.compile(req).body)
    return adapter.normalize(status, body, req)


def probe(adapter, server) -> dict:
    """Exercise each capability and return {capability name: bool} for all of CAPABILITIES.

    Rule: a probe must FAIL if the target ignores the feature. HTTP success and an
    accepted field prove nothing. Go through adapter and server with build_request.
    A capability the adapter emulates counts as verified if the emulated behaviour is
    observed (the emulation is visible in EffectiveRequest.emulations).
    """
    raise NotImplementedError("HINT: design each probe so that ignoring the feature changes the answer")


def decide(required: set, verified: set, allow_degraded: bool = False) -> c.Decision:
    """Dispatch only if required is a subset of verified. Otherwise name what is missing."""
    raise NotImplementedError("HINT: compute the missing set, not a yes/no")


def route(req, targets, matrix, allow_degraded: bool = False):
    """Pick a target for preferred-then-fallback order.

    targets: list of (adapter, server). matrix: {adapter.target: probe result}.
    Return (index, Decision) of the first target that can dispatch. If none can:
    with allow_degraded, the earliest target with the fewest missing capabilities,
    action "degraded"; else (None, Decision("reject", missing of the preferred target)).
    """
    raise NotImplementedError("HINT: an API-shaped fallback is not a compatible one")


def field_statuses(req, effective: c.EffectiveRequest, verified: dict) -> dict:
    """Per-field status of the canonical request against the effective bytes.

    Fields reported, only when the request uses them: "system", "forced_tool",
    "strict_schema", "stop", "max_output_tokens", "temperature", "seed".
    Read effective.body (not the adapter's promises). Status, first rule that applies:
      "emulated"    the capability is listed in effective.emulations
      "dropped"     the meaning is nowhere in the body
      "weakened"    the body carries less than asked (e.g. auto tool choice, another
                    limit, strict false), or `verified` shows the target ignores it
      "transformed" the meaning was moved into another field's content
      "renamed"     same value under a different wire key
      "preserved"   same value under the same name
    Canonical names are the list above. temperature has no capability.
    """
    raise NotImplementedError("HINT: diff what was sent, not what was requested")
