"""Lab A experiment 2: one fault and one straggler under three plans for 32 GPUs. Simulated.

    python experiments/run_faults.py
"""
import pathlib
import sys

import yaml

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from fleet import Config, Fleet  # noqa: E402
from metrics import goodput, p99, tokens_in_window  # noqa: E402
from placement import (Model, capacity_lost_per_fault, expected_availability, max_resident_tokens,  # noqa: E402
                       straggler_loss)
from router import least_loaded  # noqa: E402
from trace import make_trace, zipf_shares  # noqa: E402

FIX = yaml.safe_load((LAB / "fixtures" / "plans.yaml").read_text())
MODEL, WINDOW, SLO, FAULT_AT = Model(**FIX["model"]), 150.0, (1.0, 0.04), 30.0
reload_s = FIX["reload_bytes"] / FIX["reload_bytes_per_s"]
rows, summary = [], {}
print(f"SIMULATED. detect {FIX['detect_s']} s + reload {reload_s:.0f} s")
for plan in FIX["plans"]:
    cfg = Config(plan["replicas"], prefill_tokens_per_s=plan["prefill_tokens_per_s"], cache_prefixes=0,
                 detect_s=FIX["detect_s"], reload_s=reload_s)
    fleet_rate = plan["replicas"] * plan["prefill_tokens_per_s"]
    down = (FAULT_AT, FAULT_AT + cfg.detect_s + cfg.reload_s)

    def run(tokens_per_s, faults=(), slowdowns=()):
        trace = make_trace(tokens_per_s / 2000, WINDOW, zipf_shares(1, 0), seed=5, prefix_tokens=0,
                           suffix_tokens=2000)
        f = Fleet(cfg, least_loaded)
        return f, f.run(trace, faults, slowdowns)

    # Saturated: every replica always has work, so tokens in the window measure capacity.
    base = tokens_in_window(run(1.3 * fleet_rate)[0].prefill_log, *down)
    lost = 1 - tokens_in_window(run(1.3 * fleet_rate, faults=[(FAULT_AT, 0)])[0].prefill_log, *down) / base
    slow = 1 - tokens_in_window(run(1.3 * fleet_rate, slowdowns=[(0.0, 0, 1.2)])[0].prefill_log, *down) / base
    # Same demand for every plan: 60% of the smallest fleet rate.
    demand = 0.6 * min(p["replicas"] * p["prefill_tokens_per_s"] for p in FIX["plans"])
    ok, bad = run(demand)[1], run(demand, faults=[(FAULT_AT, 0)])[1]
    row = {"plan": plan["name"], "demand_tokens_per_s": demand,
           "capacity_lost_sim": lost, "capacity_lost_model": capacity_lost_per_fault(plan["replicas"]),
           "straggler_loss_sim": slow, "straggler_loss_model": straggler_loss(1.2, plan["replicas"]),
           "availability_model": expected_availability(0.01, plan["gpus"]),
           "goodput_no_fault": goodput(ok, *SLO, WINDOW), "goodput_fault": goodput(bad, *SLO, WINDOW),
           "p99_ttft_no_fault_s": p99([j.ttft_s for j in ok]), "p99_ttft_fault_s": p99([j.ttft_s for j in bad]),
           "requests_that_lost_kv": sum(len(j.replicas) > 1 for j in bad), "recovery_s": down[1] - down[0],
           "max_resident_tokens_per_replica": max_resident_tokens(MODEL, plan["gpus"], FIX["usable_gib"], 12.89)}
    rows.append(row)
    summary[plan["name"]] = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
    print(f"{plan['name']:12s} lost/fault sim {lost:.3f} model {row['capacity_lost_model']:.3f} | straggler sim "
          f"{slow:.4f} model {row['straggler_loss_model']:.4f} | goodput {row['goodput_no_fault']:.1f} -> "
          f"{row['goodput_fault']:.1f} req/s | p99 TTFT {row['p99_ttft_no_fault_s']:.2f} -> "
          f"{row['p99_ttft_fault_s']:.2f} s | rerouted {row['requests_that_lost_kv']}")
path = labkit.write_run(LAB, "faults", rows, {
    "question": "How much capacity and goodput does one fault or one slow rank cost under each plan?",
    "workload": {"fixture": "fixtures/plans.yaml", "window_s": WINDOW, "slo_ttft_tpot_s": list(SLO)},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated; plan rates are assumed", "one trace seed", "independent single fault",
                          "restart without warmup; the loss rate follows from equal replicas by construction"]})
print(f"wrote {len(rows)} rows to {path}")
