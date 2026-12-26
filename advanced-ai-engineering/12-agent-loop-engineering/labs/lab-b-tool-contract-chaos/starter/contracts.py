"""Tool contracts, validation and authority (Lessons 12.2 and 12.5). Fill the bodies."""
from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass


class EffectClass(enum.Enum):
    READ_ONLY = "read_only"
    IDEMPOTENT_WRITE = "idempotent_write"   # the receiver deduplicates by call_id
    REVERSIBLE_WRITE = "reversible_write"   # can be compensated, but a repeat is a second effect
    IRREVERSIBLE = "irreversible"


@dataclass(frozen=True)
class Param:
    type: type                       # str or int
    min: int | None = None           # inclusive, for int
    max: int | None = None           # inclusive, for int
    max_len: int | None = None       # for str; an empty string is never valid


@dataclass(frozen=True)
class ToolContract:
    name: str
    version: str
    effect_class: EffectClass
    params: dict[str, Param]         # every parameter is required
    result: dict[str, type]          # every field is required in a valid result
    object_param: str                # the argument that names the target object
    value_param: str | None = None   # the int argument that a value limit applies to
    timeout_s: float = 5.0
    settle_s: float = 0.0            # writes: read-back is complete this long after t_end_s
    max_age_s: float = 5.0           # reads: oldest acceptable as_of_s, measured at arrival
    needs_approval: bool = False
    # precondition(server, args) -> None if it holds, else the reason it does not
    precondition: Callable | None = None


@dataclass(frozen=True)
class Grant:
    """What one caller may do with one tool."""
    objects: frozenset[str]
    max_value: int | None = None


@dataclass(frozen=True)
class Approval:
    """A decision by an approver. It covers exactly one intent."""
    approval_id: str
    caller: str
    intent_hash: str
    expires_s: float                 # valid while now < expires_s


def intent_hash(tool: str, version: str, args: dict) -> str:
    """Stable hex digest of what is being asked for. Key order must not matter.
    Any change of tool, contract version, argument value or value type changes it."""
    raise NotImplementedError("HINT: hash a canonical serialization")


def build_catalog() -> dict[str, ToolContract]:
    """The four contracts from the table in this lab's README, keyed by tool name.
    All have version "1.0"."""
    raise NotImplementedError("HINT: read the server's documented behaviour for settle_s and effect class")


def validate_args(contract: ToolContract, args: dict) -> list[str]:
    """V_schema. Return one message per problem, [] if valid. Report missing, unknown,
    wrong-typed and out-of-range arguments. True and False are not integers here."""
    raise NotImplementedError("HINT: an unknown argument is an error, not something to drop")


def authorize(contract: ToolContract, args: dict, caller: str, grants: dict[tuple[str, str], Grant],
              approval: Approval | None, now_s: float) -> str | None:
    """V_policy. Return None if allowed, else the reason for refusal.

    grants maps (caller, tool name) to a Grant. The target object must be granted,
    the value must not exceed max_value (when both exist), and a contract with
    needs_approval requires an unexpired approval for this caller and this exact intent.
    """
    raise NotImplementedError("HINT: which record binds caller, object, value and time?")
