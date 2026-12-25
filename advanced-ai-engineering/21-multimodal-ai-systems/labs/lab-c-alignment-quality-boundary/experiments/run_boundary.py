"""Which representation budgets are admissible, at several suite sizes (SYNTHETIC quality).

    python experiments/run_boundary.py
Commit margins, slices and suite sizes (fixtures/plan.json) before running.
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import boundary  # noqa: E402
import quality  # noqa: E402

plan = json.loads((LAB / "fixtures" / "plan.json").read_text())
margins, share = plan["margins"], quality.TRAFFIC
rows, summary = [], []
for n in plan["n_per_slice"]:
    for seed in plan["seeds"]:
        suite = quality.make_suite(n, seed)
        for name, (positions, _) in quality.SETTINGS.items():
            if name == quality.BASELINE:
                continue
            lower = {s: boundary.paired_lower_bound(suite[s][quality.BASELINE], suite[s][name], seed=seed)
                     for s in margins}
            # Aggregate: a pooled suite with each slice's items counted by its traffic share.
            weight = {s: round(share[s] * 10) for s in margins}
            agg_base = [x for s in margins for x in suite[s][quality.BASELINE][: n * weight[s] // 7]]
            agg_set = [x for s in margins for x in suite[s][name][: n * weight[s] // 7]]
            agg = boundary.paired_lower_bound(agg_base, agg_set, seed=seed)
            rows.append({"n": n, "seed": seed, "setting": name, "positions": positions,
                         "aggregate_lower": agg, "aggregate_pass": agg >= -2.0,
                         "slices_lower": lower, "slices_pass": boundary.admissible(lower, margins),
                         "prefill_ms": positions * plan["prefill_ms_per_position"],
                         "kv_mib": positions / 8})
    for name in quality.SETTINGS:
        cell = [r for r in rows if r["n"] == n and r["setting"] == name]
        if cell:
            s = {"n": n, "setting": name, "positions": cell[0]["positions"],
                 "aggregate_pass_seeds": sum(r["aggregate_pass"] for r in cell),
                 "all_slices_pass_seeds": sum(r["slices_pass"] for r in cell),
                 "mean_lower": {k: round(sum(r["slices_lower"][k] for r in cell) / len(cell), 1)
                                for k in margins}}
            summary.append(s)
            print(s)

path = labkit.write_run(LAB, "boundary", rows, {
    "question": "CLM-018: does a setting that passes aggregate quality fail a required slice?",
    "workload": {"plan": plan, "traffic_share": share},
    "aggregated_metrics": {"cells": summary},
    "known_limitations": ["quality outcomes come from an assumed model in quality.py, not from any VLM"],
})
print(f"wrote {len(rows)} rows to {path}")
