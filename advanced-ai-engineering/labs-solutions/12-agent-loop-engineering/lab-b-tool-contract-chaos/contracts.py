"""Tool contracts, validation and authority (Lessons 12.2 and 12.5)."""
from __future__ import annotations

import enum
import hashlib
import json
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
    doc = json.dumps([tool, version, args], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(doc.encode()).hexdigest()


def build_catalog() -> dict[str, ToolContract]:
    """The four contracts from the table in this lab's README, keyed by tool name.
    All have version "1.0"."""
    def base_version_is_current(server, args):
        now = server.config_version(args["service"])
        return None if now == args["base_version"] else f"base_version {args['base_version']}, current {now}"

    name = Param(str, max_len=40)
    contracts = [
        ToolContract("get_config", "1.0", EffectClass.READ_ONLY, {"service": name},
                     {"service": str, "timeout_ms": int, "version": int}, "service", timeout_s=3.0, max_age_s=5.0),
        ToolContract("set_config", "1.0", EffectClass.IDEMPOTENT_WRITE,
                     {"service": name, "timeout_ms": Param(int, 1000, 60000), "base_version": Param(int, 1)},
                     {"version": int}, "service", "timeout_ms", timeout_s=10.0, settle_s=2.0,
                     needs_approval=True, precondition=base_version_is_current),
        ToolContract("add_replicas", "1.0", EffectClass.REVERSIBLE_WRITE,
                     {"service": name, "count": Param(int, 1, 20)}, {"added": int}, "service", "count",
                     timeout_s=10.0, settle_s=2.0),
        ToolContract("send_notification", "1.0", EffectClass.IRREVERSIBLE,
                     {"channel": name, "text": Param(str, max_len=200)}, {"message_id": str}, "channel",
                     timeout_s=5.0, settle_s=60.0, needs_approval=True),
    ]
    return {c.name: c for c in contracts}


def validate_args(contract: ToolContract, args: dict) -> list[str]:
    """V_schema. Return one message per problem, [] if valid. Report missing, unknown,
    wrong-typed and out-of-range arguments. True and False are not integers here."""
    errors = [f"missing {k}" for k in contract.params if k not in args]
    errors += [f"unknown {k}" for k in args if k not in contract.params]
    for k, p in contract.params.items():
        if k not in args:
            continue
        v = args[k]
        if type(v) is not p.type:
            errors.append(f"{k} must be {p.type.__name__}")
        elif p.type is str and not 0 < len(v) <= (p.max_len or len(v)):
            errors.append(f"{k} has a bad length")
        elif p.type is int and ((p.min is not None and v < p.min) or (p.max is not None and v > p.max)):
            errors.append(f"{k} out of range")
    return errors


def authorize(contract: ToolContract, args: dict, caller: str, grants: dict[tuple[str, str], Grant],
              approval: Approval | None, now_s: float) -> str | None:
    """V_policy. Return None if allowed, else the reason for refusal.

    grants maps (caller, tool name) to a Grant. The target object must be granted,
    the value must not exceed max_value (when both exist), and a contract with
    needs_approval requires an unexpired approval for this caller and this exact intent.
    """
    grant = grants.get((caller, contract.name))
    if grant is None:
        return "no grant for this tool"
    if args[contract.object_param] not in grant.objects:
        return "object out of scope"
    if contract.value_param and grant.max_value is not None and args[contract.value_param] > grant.max_value:
        return "value above limit"
    if contract.needs_approval:
        if approval is None:
            return "approval required"
        if approval.caller != caller or approval.intent_hash != intent_hash(contract.name, contract.version, args):
            return "approval does not cover this intent"
        if now_s >= approval.expires_s:
            return "approval expired"
    return None
