"""Offered-outcome ledger, offered metrics, trajectories and run manifests."""
from __future__ import annotations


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
    raise NotImplementedError("HINT: start from what was offered, then look up what happened to each.")


def is_good(row, q_min: float, l_max: float, c_max: float) -> bool:
    """Accepted and quality >= q_min and latency <= l_max and cost <= c_max."""
    raise NotImplementedError("HINT: four conditions, all required.")


def offered_metrics(ledger, window_s: float, q_min: float, l_max: float, c_max: float) -> dict:
    """{"offered","accepted","good": counts, "goodput": good/window_s,
    "offered_success": good/offered, "conditional_quality": good/accepted (None if no
    accepted), "states": {state: count for every state in STATES}}."""
    raise NotImplementedError("HINT: Lesson 15.5: which denominator does each number use?")


def trajectory_success(ledger, q_min: float, l_max: float, c_max: float) -> dict:
    """{session_id: bool}. A session succeeds only if every one of its requests is good
    and none has a duplicate or unauthorized effect."""
    raise NotImplementedError("HINT: a right answer after a second refund is not a success.")


def run_manifest(**fields) -> dict:
    """Immutable run identity. Every name in MANIFEST_FIELDS is required and no other
    is allowed (ValueError). Returns the fields plus "hash": SHA-256 of their canonical
    JSON."""
    raise NotImplementedError("HINT: a run you cannot identify cannot be compared.")


def manifest_diff(a: dict, b: dict) -> list:
    """Names of differing fields, in MANIFEST_FIELDS order (the order of the pipeline)."""
    raise NotImplementedError("HINT: report every differing field, earliest first.")


def document_stderr(values) -> float:
    """sd(ddof=1) / sqrt(n) over per-document values, every document independent."""
    raise NotImplementedError("HINT: what a harness standard error for a mean computes (Lesson 15.6).")


def block_stderr(values, blocks) -> float:
    """sd(ddof=1) / sqrt(G) over the G block means."""
    raise NotImplementedError("HINT: block means first.")
