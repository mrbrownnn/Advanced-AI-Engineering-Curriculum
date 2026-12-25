"""Does the planned critical path predict the first-output time of a SIMULATED server?

    python experiments/run_ledger.py
Commit report.md sections 1-2 (including your tolerance) first.
"""
import argparse
import json
import pathlib
import statistics
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import fake_server  # noqa: E402
import ledger  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--tolerance", type=float, default=0.05, help="relative error you pre-registered")
args = p.parse_args()
costs = json.loads((LAB / "fixtures" / "inputs.json").read_text())["stage_costs_ms"]

rows, summary = [], []
for workers in (1, 2):
    for n in (0, 1, 2, 4, 8):
        plan = ledger.predict_timeline(costs, n, workers)
        predicted = max(s["end"] for s in plan)
        errs, cell = [], []
        for seed in range(20):
            run = fake_server.measure(costs, n, workers, seed)
            measured = run["t_emit"] - run["t_arrive"]
            row = {"images": n, "workers": workers, "seed": seed, "predicted_ms": predicted,
                   "measured_ms": measured, "sum_of_spans_ms": ledger.sum_of_spans(run["spans"]),
                   "unledgered_ms": ledger.unledgered_ms(run["spans"], run["t_arrive"], run["t_emit"]),
                   "critical_path": ledger.critical_path(run["spans"])}
            rows.append(row)
            cell.append(row)
            errs.append(abs(predicted - measured) / measured)
        s = {"images": n, "workers": workers, "predicted_ms": predicted,
             "measured_median_ms": round(statistics.median(r["measured_ms"] for r in cell), 1),
             "sum_of_spans_median_ms": round(statistics.median(r["sum_of_spans_ms"] for r in cell), 1),
             "unledgered_median_ms": round(statistics.median(r["unledgered_ms"] for r in cell), 1),
             "max_rel_error": round(max(errs), 4), "within_tolerance": max(errs) <= args.tolerance}
        summary.append(s)
        print(s)

path = labkit.write_run(LAB, "ledger", rows, {
    "question": "Does the planned critical path predict simulated first-output time?",
    "workload": {"stage_costs_ms": costs, "tolerance": args.tolerance, "seeds": 20},
    "aggregated_metrics": {"cells": summary},
    "known_limitations": ["SIMULATED server; says nothing about any real system"],
})
print(f"wrote {len(rows)} rows to {path}")
