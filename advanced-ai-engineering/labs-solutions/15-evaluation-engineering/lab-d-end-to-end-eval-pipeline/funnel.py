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
    out, to_detect = {}, {}
    for s in stages:
        others = set().union(*(t["blocks"] for t in stages if t is not s))
        unique = (s["blocks"] - others) & set(defects)
        out[s["name"]] = {
            "cost": s["cost"], "found": len(s["blocks"] & set(defects)), "unique": len(unique),
            "severe_unique": sum(defects[d] == "severe" for d in unique),
            "cost_per_unique": s["cost"] / len(unique) if unique else None,
            "false_blocks": len(s["blocks"] & clean)}
    total = 0.0
    for s in stages:
        total += s["cost"]
        for d in s["blocks"] & set(defects):
            to_detect.setdefault(d, total)
    return {"stages": out, "escaped": sorted(set(defects) - set(to_detect)), "cost_to_detect": to_detect}
