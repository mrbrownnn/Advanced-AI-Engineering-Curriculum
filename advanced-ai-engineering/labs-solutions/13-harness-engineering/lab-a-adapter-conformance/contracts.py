"""Typed contracts shared by the harness and the fake providers. Provided plumbing.

Read this file first. "Canonical" means provider-neutral application meaning.
"""
from __future__ import annotations

from dataclasses import dataclass

# Capability names. A request needs some of them; a target has some of them.
SYSTEM_ROLE = "system_role"
FORCED_TOOL = "forced_tool_choice"
STRICT_SCHEMA = "strict_schema"
STOP = "stop_sequences"
USAGE = "usage"                  # input AND output token counts are reported
OUTPUT_LIMIT = "output_limit"    # the requested max_output_tokens is honored, up to 100
CONTEXT = "context_history"      # a history of 100 words is not silently cut
SEED = "seed"
CAPABILITIES = (SYSTEM_ROLE, FORCED_TOOL, STRICT_SCHEMA, STOP, USAGE, OUTPUT_LIMIT, CONTEXT, SEED)


class ContractError(ValueError):
    """The application's request is not a valid canonical request."""


@dataclass(frozen=True)
class Message:
    role: str   # "system" | "user" | "assistant"
    text: str


@dataclass(frozen=True)
class Tool:
    name: str
    schema: dict


@dataclass(frozen=True)
class CanonicalRequest:
    task_id: str
    prompt_version: str
    messages: tuple            # tuple[Message], order is meaning
    max_output_tokens: int     # whitespace-separated words in this lab
    temperature: float
    tools: tuple = ()          # tuple[Tool]
    forced_tool: str | None = None
    output_schema: dict | None = None
    strict_schema: bool = False
    stop: tuple = ()           # tuple[str]
    seed: int | None = None
    require_usage: bool = False


@dataclass(frozen=True)
class EffectiveRequest:
    target: str                # "alpha" | "beta"
    adapter_version: str
    body: bytes                # the exact bytes sent
    emulations: tuple = ()     # capability names the adapter itself provides


@dataclass(frozen=True)
class NormalizedResponse:
    kind: str                  # "text" | "tool_call" | "refusal" | "error"
    raw: bytes                 # transport truth, never discarded
    text: str | None = None
    tool_name: str | None = None
    tool_args: dict | None = None
    finish_reason: str | None = None   # "end" | "stop" | "length" | "tool"
    input_tokens: int | None = None    # None means NOT REPORTED, never 0
    output_tokens: int | None = None
    total_tokens: int | None = None
    error_class: str | None = None     # "invalid_request" | "overloaded"
    emulated: tuple = ()


@dataclass(frozen=True)
class Decision:
    action: str                # "dispatch" | "degraded" | "reject"
    missing: tuple = ()        # sorted capability names
