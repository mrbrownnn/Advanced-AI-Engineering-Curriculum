"""Lab B experiment 2: real stage timings of a tiny untrained model on this CPU.

These are real measurements, but of a toy. Report the ratios between stages and the spread,
never the milliseconds as a prediction for a VLA.

    python experiments/run_stand_in.py
"""
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from latency import max_rate, prefix_tokens, quantile, timed_call  # noqa: E402
from schedule import run, summary  # noqa: E402
from stand_in import ACTION_DIMS, PATCH, SIDE, TEXT, StandIn  # noqa: E402

CALLS = 120
CELLS = {1: (("tokens", 1), ("tokens", 8), ("head", 1), ("head", 8)), 2: (("tokens", 1), ("head", 8))}
STAGES = ("capture", "preprocess", "prefill", "action", "total")
rows, table = [], {}
for images, cells in CELLS.items():
    model = StandIn(images)
    prefix = model.prefill(model.preprocess(model.capture()))["prefix"]
    want = prefix_tokens(images, SIDE, PATCH, TEXT)
    print(f"{images} camera(s): prefix {prefix} tokens, formula {want}")
    for scheme, chunk in cells:
        fresh = StandIn(images)
        first = timed_call(fresh, scheme, chunk, ACTION_DIMS, time.perf_counter)
        calls = [timed_call(fresh, scheme, chunk, ACTION_DIMS, time.perf_counter) for _ in range(CALLS)]
        name = f"{images} cam / {scheme} / H={chunk}"
        q = {s: {f"p{int(p * 100)}": quantile([c[s] for c in calls], p) * 1e3 for p in (0.5, 0.95, 1.0)} for s in STAGES}
        limit = max_rate(q["total"]["p95"] / 1e3, chunk)
        at = {f"{share:.0%} of f_max": summary(run([c["total"] for c in calls], chunk, share * limit, "overlapped"),
                                               chunk, share * limit)["late_share"] for share in (0.8, 1.0, 1.1)}
        table[name] = {"ms": q, "first_call_ms": first["total"] * 1e3, "f_max_p95": limit, "late_share": at}
        rows += [{"cell": name, "call": i, **c} for i, c in enumerate([first] + calls)]
        print(f"  {name:22s} p50 ms: " + "  ".join(f"{s} {q[s]['p50']:.2f}" for s in STAGES)
              + f" | total p95 {q['total']['p95']:.2f} max {q['total']['p100']:.2f} first {first['total'] * 1e3:.2f}"
              f" | f_max at p95 {limit:.0f} Hz | late " + ", ".join(f"{v:.0%} at {k}" for k, v in at.items()))
path = labkit.write_run(LAB, "stand-in", rows, {
    "question": "Where does the time of one call go, and how far is p95 from p50?",
    "workload": {"configuration": f"StandIn, {CALLS} calls per cell after the first, one thread"},
    "aggregated_metrics": table,
    "confidence": {"method": "nearest-rank quantiles over calls in one process", "confidence_level": None, "intervals": {}},
    "known_limitations": ["tiny untrained CPU model, not a VLA", "synthetic camera frames",
                          "other programs on this machine add noise"]})
print(f"wrote {len(rows)} rows to {path}")
