"""Offered-outcome ledger, offered metrics, trajectories and run manifests."""
from __future__ import annotations

import hashlib
import json

import numpy as np

STATES = ("accepted", "timeout", "refusal", "invalid_output", "tool_failure", "abandoned", "unfinished")
MANIFEST_FIELDS = ("dataset_hash", "system_revision", "harness_revision", "grader_revision",
                   "judge_prompt_hash", "parser_version", "generation_settings", "seed", "environment")


def build_ledger(offered, events) -> list:
    """One row per OFFERED request, in offered order. The offered list is the authority.

    Row: {"request_id","user_id","session_id","turn","slice","state","attempts",
          "quality","latency_s","cost","duplicate_effects","unauthorized_effects"}.
    - state: state of the "end" event with the highest attempt number (log order means
      nothing). No end event: "abandoned" if the session has an "abandoned" event,
      else "unfinished".
    - attempts: number of end events; latency_s and cost: summed over all of them.
    - quality: of the final attempt if accepted, else None.
    - duplicate_effects: effect events beyond the first for each idempotency key.
    - unauthorized_effects: effect events with authorized False.
    An end or effect event for a request that was not offered raises ValueError.
    """
    known = {r["request_id"] for r in offered}
    ends, effects, abandoned = {}, {}, set()
    for e in events:
        if e["type"] == "abandoned":
            abandoned.add(e["session_id"])
            continue
        if e["request_id"] not in known:
            raise ValueError(f"event for a request never offered: {e['request_id']}")
        (ends if e["type"] == "end" else effects).setdefault(e["request_id"], []).append(e)
    ledger = []
    for r in offered:
        rid = r["request_id"]
        done = sorted(ends.get(rid, []), key=lambda e: e["attempt"])
        if done:
            state = done[-1]["state"]
        else:
            state = "abandoned" if r["session_id"] in abandoned else "unfinished"
        keys = [e["key"] for e in effects.get(rid, [])]
        row = {k: r[k] for k in ("request_id", "user_id", "session_id", "turn", "slice")}
        row.update(state=state, attempts=len(done),
                   quality=done[-1]["quality"] if state == "accepted" else None,
                   latency_s=float(sum(e["latency_s"] for e in done)),
                   cost=float(sum(e["cost"] for e in done)),
                   duplicate_effects=len(keys) - len(set(keys)),
                   unauthorized_effects=sum(not e["authorized"] for e in effects.get(rid, [])))
        ledger.append(row)
    return ledger


def is_good(row, q_min: float, l_max: float, c_max: float) -> bool:
    """Accepted and quality >= q_min and latency <= l_max and cost <= c_max."""
    return (row["state"] == "accepted" and row["quality"] >= q_min
            and row["latency_s"] <= l_max and row["cost"] <= c_max)


def offered_metrics(ledger, window_s: float, q_min: float, l_max: float, c_max: float) -> dict:
    """{"offered","accepted","good": counts, "goodput": good/window_s,
    "offered_success": good/offered, "conditional_quality": good/accepted (None if no
    accepted), "states": {state: count for every state in STATES}}."""
    states = {s: 0 for s in STATES}
    for row in ledger:
        states[row["state"]] += 1
    good = sum(is_good(r, q_min, l_max, c_max) for r in ledger)
    accepted = states["accepted"]
    return {"offered": len(ledger), "accepted": accepted, "good": good, "goodput": good / window_s,
            "offered_success": good / len(ledger) if ledger else None,
            "conditional_quality": good / accepted if accepted else None, "states": states}


def trajectory_success(ledger, q_min: float, l_max: float, c_max: float) -> dict:
    """{session_id: bool}. A session succeeds only if every one of its requests is good
    and none has a duplicate or unauthorized effect."""
    out = {}
    for r in ledger:
        ok = is_good(r, q_min, l_max, c_max) and not r["duplicate_effects"] and not r["unauthorized_effects"]
        out[r["session_id"]] = out.get(r["session_id"], True) and ok
    return out


def run_manifest(**fields) -> dict:
    """Immutable run identity. Every name in MANIFEST_FIELDS is required and no other
    is allowed (ValueError). Returns the fields plus "hash": SHA-256 of their canonical
    JSON."""
    if set(fields) != set(MANIFEST_FIELDS):
        raise ValueError(f"missing {sorted(set(MANIFEST_FIELDS) - set(fields))}, "
                         f"unknown {sorted(set(fields) - set(MANIFEST_FIELDS))}")
    blob = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return {**fields, "hash": hashlib.sha256(blob.encode()).hexdigest()}


def manifest_diff(a: dict, b: dict) -> list:
    """Names of differing fields, in MANIFEST_FIELDS order (the order of the pipeline)."""
    return [f for f in MANIFEST_FIELDS if a[f] != b[f]]


def document_stderr(values) -> float:
    """sd(ddof=1) / sqrt(n) over per-document values, every document independent."""
    v = np.asarray(values, float)
    return float(v.std(ddof=1) / np.sqrt(len(v)))


def block_stderr(values, blocks) -> float:
    """sd(ddof=1) / sqrt(G) over the G block means."""
    values, blocks = np.asarray(values, float), np.asarray(blocks)
    return document_stderr([values[blocks == b].mean() for b in np.unique(blocks)])
