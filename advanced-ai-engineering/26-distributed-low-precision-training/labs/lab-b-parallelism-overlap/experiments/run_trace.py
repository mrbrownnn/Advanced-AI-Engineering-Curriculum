"""Lab B experiment 2: analyze the fixture trace, predict a rebucketing, then remeasure. SYNTHETIC trace.

    python experiments/run_trace.py
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_report import step_report  # noqa: E402
from overlap import bucket_table, compute_slowdown, serial_channel  # noqa: E402
from tracegen import build  # noqa: E402

LAUNCH, PER_LAYER = 3.0, 13.0       # ms, the collective model of the trace generator
PLANS = {"8 buckets": [[i] for i in range(7, -1, -1)], "4 buckets": [[7, 6], [5, 4], [3, 2], [1, 0]],
         "2 buckets": [[7, 6, 5, 4], [3, 2, 1, 0]], "1 bucket": [list(range(8))],
         "4, small last": [[7, 6, 5], [4, 3], [2, 1], [0]], "4, layer 7 in the last": [[6, 5], [4, 3], [2, 1], [0, 7]]}
events, quiet = (json.loads((LAB / "fixtures" / f).read_text())["traceEvents"]
                 for f in ("step.trace.json", "step_quiet.trace.json"))
for r in bucket_table(events):
    print({k: round(v, 1) for k, v in r.items()})
print("compute slowdown beside collectives:", round(compute_slowdown(events, quiet), 3))

# Prediction from the QUIET trace: gradients arrive as if collectives cost compute nothing.
done = {int(e["name"][-1]): (e["ts"] + e["dur"]) / 1000 for e in quiet if e["name"].startswith("backward")}
end = max(done.values())
rows = []
for name, plan in PLANS.items():
    spans = serial_channel([max(done[x] for x in b) for b in plan], [LAUNCH + PER_LAYER * len(b) for b in plan])
    predicted = max(end, max(b for _, b in spans))
    real = build(plan, contention=1.2)
    report, table = step_report(real), bucket_table(real)
    rows.append({"plan": name, "comm_ms": report["comm_ms"], "predicted_step_ms": predicted, "step_ms": report["step_ms"],
                 "overlap_percent": report["overlap_percent"], "exposed_ms": sum(r["exposed"] for r in table),
                 "tail_ms": report["step_ms"] - max(e["ts"] + e["dur"] for e in real if e["cat"] == "compute") / 1000,
                 "compute_slowdown": compute_slowdown(real, quiet)})
    print(f"{name:24s}", {k: round(v, 2) for k, v in rows[-1].items() if k != "plan"})
path = labkit.write_run(LAB, "trace", rows, {
    "question": "Which bucket plan has the shortest step, and does the quiet-trace prediction hold?",
    "workload": {"configuration": "8 layers, 2 compute streams, contention 1.2, synthetic"},
    "aggregated_metrics": {r["plan"]: r for r in rows},
    "known_limitations": ["the trace is generated", "contention is one constant factor"]})
print(f"wrote {len(rows)} rows to {path}")
