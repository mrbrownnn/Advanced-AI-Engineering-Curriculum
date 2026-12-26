"""One versioned gate, shared by every candidate (Lesson 24.5)."""
from __future__ import annotations


def contract_hash(contract: dict) -> str:
    """SHA-256 hex digest of the contract's content.

    Key order must not matter. Any changed value must change the hash.
    """
    raise NotImplementedError("HINT: serialize to one canonical text first.")


def gate_failures(gate: dict, evidence: dict) -> list[str]:
    """Names of the predicates that fail, in the gate's order. An empty list means pass.

    gate: see fixtures/world.py GATE. evidence has
      "quality":  {slice: (low, high)}, candidate minus baseline in points, higher is better
      "latency":  {predicate: observed value}
      "failures": failed requests, "requests": all requests sent
    Predicate names: "quality/<slice>", "latency/<name>", "failure_rate".
    Quality is noninferiority: the low end of the interval must be strictly above -margin.
    A latency equal to its limit passes. Missing evidence fails its predicate.
    """
    raise NotImplementedError("HINT: what should a candidate get for a slice nobody measured?")


def comparable(gate: dict, candidates: dict[str, dict]) -> list[str]:
    """Names of the candidates whose cost may be reported, in the given order."""
    raise NotImplementedError("HINT: the gate comes before the cost.")
