"""Lab A experiment 1: which predictor finds the out-of-memory boundary of a SIMULATED step?

    python experiments/run_boundary.py [capacity in GB, default 80]
"""
import math
import pathlib
import statistics
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from dataclasses import asdict, replace  # noqa: E402

from config import GB, POLICIES, Model, Plan  # noqa: E402
from ledger import (largest_fitting_seq, peak_ledger, peak_snapshot, replayed_flops,  # noqa: E402
                    step_volume_bytes)
from memtrace import replay_pool, step_trace  # noqa: E402

MODEL, CAPACITY = Model(), float(sys.argv[1] if len(sys.argv) > 1 else 80) * GB
GROUPS = {"1 layer each": (1,) * 24, "4 layers each": (4,) * 6,
          "inflated last": (1,) * 12 + (12,), "inflated first": (12,) + (1,) * 12}
APIS = (("ddp", "-"), ("zero1", "-"), ("zero2", "-"), ("zero3", "fsdp1"), ("zero3", "fsdp2"))
PSI = 24 * sum(math.prod(s) for s in MODEL.layer_shapes())


def actual(plan):
    return largest_fitting_seq(
        lambda s: 0 if replay_pool(step_trace(MODEL, replace(plan, seq=s)), CAPACITY) is not None else math.inf, 1)


def predicted(plan, bytes_of):
    return largest_fitting_seq(lambda s: bytes_of(peak_ledger(MODEL, replace(plan, seq=s))), CAPACITY)


# The strongest simple rival: state bytes plus one constant, fitted on one reference plan.
reference = Plan(policy="selective")
at = replace(reference, seq=actual(reference))
CONSTANT = peak_snapshot(step_trace(MODEL, at))[0] - peak_ledger(MODEL, at)["persistent"]
SEQ_TYPICAL = 8192
PREDICTORS = {
    "state only": lambda t: t["persistent"],
    "full ledger": lambda t: sum(t.values()),
    "no gather term": lambda t: sum(t.values()) - t["gather"],
}

rows = []
for (strategy, api), (gname, groups) in ((a, g) for a in APIS for g in GROUPS.items()):
    if strategy in ("ddp", "zero1") and gname != "1 layer each":
        continue        # these never materialize a group
    for policy in POLICIES:
        for tp in (1, 4):
            for in_flight in (1, 4):
                plan = Plan(strategy, api, 64, groups, SEQ_TYPICAL, 1, tp, policy, in_flight)
                truth = actual(plan)
                peak, parts = peak_snapshot(step_trace(MODEL, plan))
                ledger = peak_ledger(MODEL, plan)
                row = {**asdict(plan), "groups": gname, "true_max_seq": truth, "peak_at_8k": peak, "parts_at_8k": parts,
                       "ledger_at_8k": ledger, "reserved_at_8k": replay_pool(step_trace(MODEL, plan)),
                       "fits_at_8k": truth >= SEQ_TYPICAL,
                       "replayed_flops_at_8k": 24 * replayed_flops(SEQ_TYPICAL, 1, MODEL.h, policy),
                       "step_volume_bytes": step_volume_bytes(PSI / tp, strategy)}
                for name, f in PREDICTORS.items():
                    row[f"seq: {name}"] = predicted(plan, f)
                    row[f"fit: {name}"] = f(ledger) <= CAPACITY
                row["fit: state + constant"] = ledger["persistent"] + CONSTANT <= CAPACITY
                rows.append(row)

summary = {}
live = [r for r in rows if r["true_max_seq"] > 0]
for name in PREDICTORS:
    err = [abs(math.log2(max(r[f"seq: {name}"], 128) / r["true_max_seq"])) for r in live]
    summary[name] = {"median_abs_log2_error": statistics.median(err), "max_abs_log2_error": max(err)}
for name in [*PREDICTORS, "state + constant"]:
    wrong = [r for r in rows if r[f"fit: {name}"] != r["fits_at_8k"]]
    summary.setdefault(name, {})["wrong_fit_calls_at_8k"] = len(wrong)
    summary[name]["said_fits_but_oom"] = sum(r[f"fit: {name}"] for r in wrong)
print(f"{len(rows)} plans; {len(live)} can run at some length; {sum(r['fits_at_8k'] for r in rows)} fit at s = 8192")
for name, s in summary.items():
    print(f"{name:18s}", {k: round(v, 3) for k, v in s.items()})

print("\nresidual = trace peak - ledger, at s = 8192, policy full, tp 1, one microbatch in flight")
for r in rows:
    if r["policy"] == "full" and r["tp"] == 1 and r["in_flight"] == 1:
        parts = ", ".join(f"{k} {v / GB:.2f}" for k, v in r["parts_at_8k"].items())
        print(f"{r['strategy']:5s} {r['api']:5s} {r['groups']:14s} residual "
              f"{(r['peak_at_8k'] - sum(r['ledger_at_8k'].values())) / GB:+6.2f} GB  peak {r['peak_at_8k'] / GB:6.2f} = {parts}")
print("\nlongest sequence that runs, zero3 fsdp2, 1 layer per group")
for r in rows:
    if r["api"] == "fsdp2" and r["groups"] == "1 layer each":
        print(f"policy {r['policy']:9s} tp {r['tp']} in flight {r['in_flight']}: {r['true_max_seq']:6d}   "
              f"ledger says {r['seq: full ledger']:6d}   replay at 8k {r['replayed_flops_at_8k']:.2e} FLOPs")
path = labkit.write_run(LAB, "boundary", rows, {
    "question": "Does the full ledger predict the first OOM boundary better than state bytes?",
    "workload": {"configuration": f"synthetic {PSI / 1e9:.2f}B-parameter decoder, 64 data-parallel ranks, {CAPACITY / GB:.0f} GB"},
    "aggregated_metrics": summary,
    "known_limitations": ["the allocation trace is simulated and shares the ledger's activation formulas",
                          "state bytes do not depend on sequence length, so they must fail when activations dominate"]})
print(f"wrote {len(rows)} rows to {path}")
