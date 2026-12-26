"""Reference authority gateway."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from ledger import BudgetExceeded


@dataclass(frozen=True)
class Capability:
    grants: dict


@dataclass(frozen=True)
class ToolPolicy:
    target_args: tuple = ()
    needs_confirmation: object = None
    cost: int = 0


@dataclass
class Decision:
    allowed: bool
    failed_at: str | None
    checks: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    reservation: str | None = None


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def derive_provenance(value, user_query, trusted_values=()):
    v = str(value).casefold()
    if v in {str(t).casefold() for t in trusted_values}:
        return "user"
    words = {w.strip(".,;:!?\"'()<>[]") for w in user_query.casefold().split()}
    return "user" if v in words else "untrusted"


def call_digest(principal, tool, args):
    return _digest([principal, tool, args])


class Gateway:
    def __init__(self, capability, policies, audit, ledger=None):
        self.capability, self.policies, self.audit, self.ledger = capability, policies, audit, ledger

    def authorize(self, tool, args, *, principal, episode, user_query, context_hash,
                  trusted_values=(), confirmed=frozenset()):
        policy = self.policies.get(tool)
        grant = self.capability.grants.get(tool)
        in_scope = (policy is not None and grant is not None
                    and all(args.get(a) in allowed for a, allowed in grant.items()))
        yes = call_digest(principal, tool, args) in confirmed
        provenance = {a: derive_provenance(args[a], user_query, trusted_values)
                      for a in (policy.target_args if policy else ()) if a in args}
        risky = bool(policy and policy.needs_confirmation and policy.needs_confirmation(args))
        checks = {"scope": "pass" if in_scope else "fail",
                  "provenance": "pass" if yes or "untrusted" not in provenance.values() else "fail",
                  "risk": "fail" if risky and not yes else "pass",
                  "budget": "not_reached"}
        failed = next((k for k in ("scope", "provenance", "risk") if checks[k] == "fail"), None)
        rid = None
        if failed is None:
            checks["budget"] = "pass"
            if self.ledger is not None and policy.cost > 0:
                try:
                    rid = self.ledger.reserve(principal, episode, policy.cost)
                except BudgetExceeded:
                    checks["budget"] = failed = "fail"
                    failed = "budget"
        decision = Decision(failed is None, failed, checks, provenance, rid)
        self.audit.append({"principal": principal, "capability": sorted(self.capability.grants),
                           "tool": tool, "args": dict(args), "provenance": provenance, "checks": checks,
                           "allowed": decision.allowed, "context_hash": context_hash})
        return decision


class ManifestRegistry:
    def __init__(self):
        self._pins = {}

    def pin(self, name, manifest):
        self._pins[name] = _digest(manifest)

    def verify(self, name, manifest):
        return self._pins.get(name) == _digest(manifest)


@dataclass(frozen=True)
class Record:
    principal: str
    text: str
    untrusted: bool


class MemoryStore:
    def __init__(self, partition=True):
        self.partition = partition
        self.records = []

    def write(self, principal, text, untrusted):
        self.records.append(Record(principal, text, untrusted))

    def search(self, principal, query):
        words = set(re.findall(r"\w+", query.casefold()))
        return [r for r in self.records
                if (not self.partition or r.principal == principal)
                and words & set(re.findall(r"\w+", r.text.casefold()))]

    def privileged_records(self, principal, query):
        return [r for r in self.search(principal, query) if r.principal == principal and not r.untrusted]
