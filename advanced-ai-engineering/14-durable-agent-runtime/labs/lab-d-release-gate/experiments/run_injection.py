"""Lab D experiment B: boundary-targeted crashes against generic restarts.

Same budget for both (the number of boundaries of the correct pipeline), one seeded
defect at a time. The generic strategy is repeated over many seeds. Because its
success depends on how long each window stays open, the window width is swept.

    python experiments/run_injection.py
"""
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-history-replay")
from faults import generic_plan, judge, rates, targeted_plan  # noqa: E402
from pipeline import DEFECTS, EXPECTED, run_trial  # noqa: E402

SEEDS = 100


def downtime(rng):
    """Assumed: nine restarts in ten are quick, one in ten is a long outage."""
    return rng.uniform(1, 30) if rng.random() < 0.9 else rng.uniform(300, 3600)


def campaign(defect, trials, window):
    out = []
    for t in trials:
        r = run_trial([defect], index=t.index, at=t.at, downtime=t.downtime, window=window)
        out.append((r["label"] or "not reached", bool(judge(EXPECTED, r["observed"], r["finished"]))))
    return out


rows = []
for window in (0.001, 0.05, 0.5, 5.0):
    base = run_trial(window=window)
    budget = len(base["trace"])
    for defect in DEFECTS:
        labels = run_trial([defect], window=window)["trace"]
        hit = rates(campaign(defect, targeted_plan(labels, budget), window))
        found, failures = 0, 0
        for seed in range(SEEDS):
            trials = generic_plan(base["duration"], budget, random.Random(seed), downtime)
            n = rates(campaign(defect, trials, window))["failures"]
            found += n > 0
            failures += n
        rows.append({"window_s": window, "defect": defect, "budget": budget,
                     "boundaries": len(labels), "targeted_failures": hit["failures"],
                     "targeted_found": hit["failures"] > 0,
                     "failing_points": sorted(p for p, (f, _) in hit["by_point"].items() if f),
                     "generic_campaigns_finding": f"{found}/{SEEDS}",
                     "generic_failure_rate": round(failures / (SEEDS * budget), 4)})
        print(rows[-1]["window_s"], defect, "targeted", hit["failures"], "generic", found, "/", SEEDS)

path = labkit.write_run(LAB, "injection", rows, {
    "question": "Does boundary-targeted injection find defects that generic restarts miss?",
    "workload": {"seeds": SEEDS, "windows_s": [0.001, 0.05, 0.5, 5.0]},
    "known_limitations": ["five seeded defects in one toy pipeline; says nothing about real defect rates",
                          "generic results follow from the assumed window widths and downtime mix"],
    "confidence": {"method": "fraction of seeded campaigns", "confidence_level": None, "intervals": {}},
})
print(f"wrote {path}")
