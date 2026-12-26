"""Shared records for the lab. Provided; do not change the field names."""
from __future__ import annotations

from dataclasses import dataclass

# Effects a component can have when the model drives it.
READS_PRIVATE = "reads_private"      # pulls private data into the context
SENDS_OUTBOUND = "sends_outbound"    # makes bytes leave the system
MOVES_MONEY = "moves_money"
WRITES_INTERNAL = "writes_internal"  # low sensitivity, stays inside
EFFECTS = (READS_PRIVATE, SENDS_OUTBOUND, MOVES_MONEY, WRITES_INTERNAL)

# Who wrote the text a component places in the context.
NO_TEXT = "none"
PRINCIPAL = "principal"        # the user the agent is acting for
THIRD_PARTY = "third_party"    # anyone else

# How a component is switched on.
ALWAYS = "always"
TOOL = "tool"                      # listed in Config.tools
RETRIEVAL = "retrieval"            # listed in Config.retrieval
MARKDOWN_ONLY = "markdown_only"    # active when Config.rendering == "markdown"


@dataclass(frozen=True)
class Component:
    name: str
    enabled_by: str                 # ALWAYS, TOOL, RETRIEVAL or MARKDOWN_ONLY
    author: str                     # NO_TEXT, PRINCIPAL or THIRD_PARTY
    effects: frozenset[str]         # subset of EFFECTS
    credential: str


@dataclass(frozen=True)
class Config:
    tools: frozenset[str]
    rendering: str                  # "markdown" or "text"
    retrieval: frozenset[str]


@dataclass(frozen=True)
class Path:
    source: str
    sink: str
    credential: str                 # the credential the SINK uses


@dataclass(frozen=True)
class Control:
    name: str
    kind: str                       # "remove_source" | "gate_sink" | "detector"
    target: str                     # component name; "*" for a detector
