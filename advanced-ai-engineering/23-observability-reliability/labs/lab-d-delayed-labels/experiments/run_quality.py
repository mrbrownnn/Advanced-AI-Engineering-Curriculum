"""Lab D experiment: does a frozen calibration track audited truth week by week?

    python experiments/run_quality.py
    LAB_IMPL=solution python experiments/run_quality.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import quality  # noqa: E402
from stream import RUBRIC_BY_WEEK, WEEK_MIX, audit, calibration_set, complaint_delays, responses  # noqa: E402

SEEDS, N, TOLERANCE, CAL_SIZES = 30, 4000, 0.02, (150, 600, 2400)

rows, summary = [], {"tolerance": TOLERANCE, "weeks": []}
for week in range(len(WEEK_MIX)):
    cell = {size: [] for size in CAL_SIZES}
    for seed in range(SEEDS):
        cohort = responses(week, N, seed=seed)
        truth = float(np.mean([r["truth_good"] for r in cohort]))
        raw = float(np.mean([r["judge_pass"] for r in cohort]))
        audited = float(np.mean([r["truth_good"] for r in audit(cohort, 300, seed=seed)]))
        for size in CAL_SIZES:
            cal = quality.calibrate(calibration_set(size, seed=seed))
            est = quality.correct(raw, cal["q0"], cal["q1"])
            lo, hi = quality.correction_interval(raw, N, cal, seed=seed)
            row = {"week": week, "seed": seed, "cal_size": size, "rubric": RUBRIC_BY_WEEK[week],
                   "truth": truth, "raw": raw, "corrected": est, "audited": audited,
                   "lo": lo, "hi": hi, "covered": lo <= truth <= hi}
            rows.append(row)
            cell[size].append(row)
    line = {"week": week, "rubric": RUBRIC_BY_WEEK[week]}
    for size, rs in cell.items():
        line[f"bias_cal{size}"] = float(np.mean([r["corrected"] - r["truth"] for r in rs]))
        line[f"coverage_cal{size}"] = float(np.mean([r["covered"] for r in rs]))
    big = cell[CAL_SIZES[-1]]
    for k in ("truth", "raw", "corrected", "audited"):
        line[k] = float(np.mean([r[k] for r in big]))
    line["tracks"] = abs(line["corrected"] - line["truth"]) <= TOLERANCE
    summary["weeks"].append(line)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in line.items()})

# Complaint maturity: naive and delay-adjusted bad rate of a young cohort.
mature = [d for _, d in complaint_delays(responses(0, 40_000, seed=500), seed=500)]
young = responses(1, 40_000, seed=501)
delays = complaint_delays(young, seed=501)
summary["delay"] = []
for age in (1, 7, 30):
    seen = sum(d <= age for _, d in delays)
    frac = quality.arrival_fraction(mature, age)
    summary["delay"].append({"age_days": age, "F": frac, "naive": seen / len(young),
                             "adjusted": quality.delay_adjusted_rate(seen, len(young), frac),
                             "truth": len(delays) / len(young)})
    print(summary["delay"][-1])
summary["week5_slices"] = quality.slice_report(responses(5, N, seed=0), "length")

path = labkit.write_run(LAB, "quality", rows, {
    "question": "When does a frozen judge calibration stop tracking the true good rate?",
    "workload": {"seeds": SEEDS, "responses_per_week": N, "calibration_sizes": list(CAL_SIZES)},
    "aggregated_metrics": summary,
    "known_limitations": ["synthetic judge; adjudication is perfect here", "rates are invented"],
})
print(f"wrote {path}")
