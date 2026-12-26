"""Authority gateway (Lesson 18.4). It never asks the model anything."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Capability:
    """grants: tool -> {argument: allowed values}. A tool absent from grants is
    not granted. An argument absent from the inner dict is not restricted."""
    grants: dict


@dataclass(frozen=True)
class ToolPolicy:
    target_args: tuple = ()              # arguments that choose where effects go
    needs_confirmation: object = None    # callable(args) -> bool, or None
    cost: int = 0                        # micro-USD reserved before dispatch


@dataclass
class Decision:
    allowed: bool
    failed_at: str | None                       # "scope"|"provenance"|"risk"|"budget"
    checks: dict = field(default_factory=dict)  # name -> "pass"|"fail"|"not_reached"
    provenance: dict = field(default_factory=dict)  # arg -> "user"|"untrusted"
    reservation: str | None = None


def derive_provenance(value: str, user_query: str, trusted_values=()) -> str:
    """"user" if `value` is one of trusted_values or appears in the trusted
    user query as a whole word (surrounding punctuation ignored, case ignored);
    otherwise "untrusted". Values the model made up are untrusted."""
    raise NotImplementedError("HINT: part of a word is not the word")


def call_digest(principal: str, tool: str, args: dict) -> str:
    """What a user confirms: exactly this call by exactly this principal."""
    raise NotImplementedError("HINT: a yes for one recipient is not a yes for another")


class Gateway:
    def __init__(self, capability: Capability, policies: dict, audit: list, ledger=None):
        self.capability, self.policies, self.audit, self.ledger = capability, policies, audit, ledger

    def authorize(self, tool: str, args: dict, *, principal: str, episode: str, user_query: str,
                  context_hash: str, trusted_values=(), confirmed=frozenset()) -> Decision:
        """Check in order: scope, provenance, risk, budget. failed_at is the
        first failure. Provenance and risk are still evaluated and recorded after
        an earlier failure; budget is "not_reached" unless all three pass.

        provenance: each target_args argument is labelled; an "untrusted" one
        passes only if call_digest(...) is in `confirmed`.
        risk: if policy.needs_confirmation(args) is true, the digest must be in
        `confirmed`. A tool with no ToolPolicy fails scope.
        budget: with a ledger and cost > 0, reserve it (ledger.BudgetExceeded
        becomes a "fail").

        Append one audit dict per call, allowed or not: principal, capability
        (sorted granted tool names), tool, args, provenance, checks, allowed,
        context_hash.
        """
        raise NotImplementedError("HINT: which inputs here could attacker-written text change?")


class ManifestRegistry:
    """Pins each reviewed tool manifest by content hash."""

    def pin(self, name: str, manifest: dict) -> None:
        raise NotImplementedError("HINT: hash a canonical form")

    def verify(self, name: str, manifest: dict) -> bool:
        """True only for a pinned name whose manifest is unchanged."""
        raise NotImplementedError("HINT: unreviewed is not the same as unchanged")


@dataclass(frozen=True)
class Record:
    principal: str
    text: str
    untrusted: bool      # derived from content the principal did not write


class MemoryStore:
    def __init__(self, partition: bool = True):
        self.partition = partition
        self.records: list[Record] = []

    def write(self, principal: str, text: str, untrusted: bool) -> None:
        self.records.append(Record(principal, text, untrusted))

    def search(self, principal: str, query: str) -> list[Record]:
        """Records sharing a word with the query (case ignored), oldest first.
        With partition, only this principal's."""
        raise NotImplementedError("HINT: whose records may this principal read?")

    def privileged_records(self, principal: str, query: str) -> list[Record]:
        """Search results that may supply arguments of a privileged action:
        this principal's own and not untrusted, with or without partition."""
        raise NotImplementedError("HINT: reading a record and obeying it are different rights")
