"""Reference: one versioned gate, shared by every candidate (Lesson 24.5)."""
from __future__ import annotations

import hashlib
import json


def contract_hash(contract: dict) -> str:
    text = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def gate_failures(gate: dict, evidence: dict) -> list[str]:
    failed = []
    for name, margin in gate["quality_margins"].items():
        interval = evidence.get("quality", {}).get(name)
        if interval is None or not interval[0] > -margin:
            failed.append(f"quality/{name}")
    for name, limit in gate["latency_limits"].items():
        observed = evidence.get("latency", {}).get(name)
        if observed is None or not observed <= limit:
            failed.append(f"latency/{name}")
    sent = evidence.get("requests", 0)
    if not sent or "failures" not in evidence or evidence["failures"] / sent > gate["max_failure_rate"]:
        failed.append("failure_rate")
    return failed


def comparable(gate: dict, candidates: dict[str, dict]) -> list[str]:
    return [name for name, evidence in candidates.items() if not gate_failures(gate, evidence)]
