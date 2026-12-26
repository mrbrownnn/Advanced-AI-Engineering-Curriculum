"""Staged evaluation: what each stage catches, what it costs, what escapes."""
from __future__ import annotations


def stage_report(stages, defects: dict, clean: set) -> dict:
    """Score a funnel over a labeled set of candidate releases.

    stages:  ordered list of {"name", "cost", "blocks": set of candidate ids it blocked},
             each stage evaluated on every candidate.
    defects: {candidate_id: "severe" | "minor"} for candidates that are truly bad.
    clean:   ids of candidates that are truly fine.

    Returns {"stages": {name: {"cost","found","unique","severe_unique",
             "cost_per_unique" (None if unique == 0),"false_blocks"}},
             "escaped": sorted defect ids no stage blocked,
             "cost_to_detect": {defect_id: cumulative cost of the stages up to and
             including the first that blocks it}} (escaped ids absent).
    "found" counts defects blocked; "unique" counts defects blocked by this stage only;
    "false_blocks" counts clean candidates it blocked.
    """
    raise NotImplementedError("HINT: Lesson 15.6 worked table: unique yield, not case count.")
