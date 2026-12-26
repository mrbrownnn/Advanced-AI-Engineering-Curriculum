"""Lab C experiment: fault library, alert delay per SLI, precision, recall, low traffic.

    python experiments/run_alerts.py              # your alerts.py
    python experiments/run_alerts.py --bugged     # starter/bugged_alerts.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import importlib  # noqa: E402

import ledger  # noqa: E402
from faults import FAULT_END, FAULT_START, FAULTS, simulate  # noqa: E402

import alerts  # noqa: E402

evaluate = importlib.import_module("bugged_alerts" if "--bugged" in sys.argv else "alerts").evaluate

SLO, SEEDS, RATE = 0.99, 10, 200.0
RULES = {"page_1h": alerts.Rule(60, 5, 14.4), "page_6h": alerts.Rule(360, 30, 6.0)}
PERIOD_REQUESTS = RATE * 30 * 24 * 60
derived = alerts.fire_time(SLO, 0.30, 60, 14.4)

rows, summary = [], {"derived_fire_min": derived, "faults": {}}
for fault in FAULTS:
    runs = {sli: [] for sli in ledger.SLIS}
    for seed in range(SEEDS):
        minutes = simulate(fault, seed=seed, rate=RATE)
        for sli in ledger.SLIS:
            series = [ledger.bad_total(m, sli) for m in minutes]
            for rname, rule in RULES.items():
                d = alerts.detection(evaluate(series, rule, SLO), FAULT_START, FAULT_END)
                if d["detected"]:
                    d["budget"] = alerts.budget_consumed(series, FAULT_START, d["delay_min"], SLO, PERIOD_REQUESTS)
                rows.append({"fault": fault, "seed": seed, "sli": sli, "rule": rname, **d})
                if rname == "page_1h":
                    runs[sli].append(d)
    cell = {}
    for sli, ds in runs.items():
        hit = [d for d in ds if d["detected"]]
        cell[sli] = {"recall": len(hit) / len(ds),
                     "delay_min": sum(d["delay_min"] for d in hit) / len(hit) if hit else None,
                     "reset_min": sum(d["reset_min"] for d in hit) / len(hit) if hit else None,
                     "budget_at_detection": sum(d["budget"] for d in hit) / len(hit) if hit else None}
    summary["faults"][fault] = cell
    print(fault, {s: (c["recall"], c["delay_min"]) for s, c in cell.items()})

# Precision of the offered SLI across all 1h runs: alerts during offered faults / all alerts.
ones = [r for r in rows if r["sli"] == "offered" and r["rule"] == "page_1h"]
true_alerts = sum(r["detected"] for r in ones if r["fault"] in ("provider_error", "timeout", "rejection", "stall"))
all_alerts = sum(r["detected"] or r["false_minutes"] > 0 for r in ones)
summary["offered_precision"] = true_alerts / all_alerts if all_alerts else None

# Healthy services with awkward traffic (any page here is false), then the same low-traffic
# guard during a real provider outage. The low-traffic tenant has a stricter 99.9% SLO.
AWKWARD = (("healthy_bursty", "none", {"profile": "bursty"}, SLO, 0),
           ("healthy_low_traffic", "none", {"rate": 0.5}, 0.999, 0),
           ("healthy_low_traffic_min100", "none", {"rate": 0.5}, 0.999, 100),
           ("outage_low_traffic", "provider_error", {"rate": 0.5}, 0.999, 0),
           ("outage_low_traffic_min100", "provider_error", {"rate": 0.5}, 0.999, 100))
for name, fault, kwargs, slo, min_events in AWKWARD:
    pages = 0
    for seed in range(SEEDS):
        series = [ledger.bad_total(m, "offered") for m in simulate(fault, seed=seed, **kwargs)]
        firing = evaluate(series, alerts.Rule(60, 5, 14.4, min_events), slo)
        pages += any(firing)
        bad, total = map(sum, zip(*series))
        rows.append({"scenario": name, "seed": seed, "firing_minutes": sum(firing),
                     "overall_error_ratio": bad / total})
    summary[f"{name}_runs_with_a_page"] = pages
    print(name, "runs with a page:", pages, "of", SEEDS)
print("derived fire time (min):", derived, "offered precision:", summary["offered_precision"])

path = labkit.write_run(LAB, "alerts-bugged" if "--bugged" in sys.argv else "alerts", rows, {
    "question": "Which faults does each SLI see, and how close is paging time to the derived time?",
    "workload": {"slo": SLO, "rate_per_min": RATE, "seeds": SEEDS},
    "aggregated_metrics": summary,
    "known_limitations": ["synthetic per-minute model", "evaluation and notification delay are zero"],
})
print(f"wrote {path}")
