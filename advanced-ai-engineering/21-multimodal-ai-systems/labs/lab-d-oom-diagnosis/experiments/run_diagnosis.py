"""Run every case against every intervention and record the signal matrix (SIMULATED).

    python experiments/run_diagnosis.py
Commit report.md sections 1-2 first, including your predicted 6 x 6 table.
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import service  # noqa: E402
from diagnose import HYPOTHESES, diagnose, intervene, removes_symptom, signature  # noqa: E402

fx = json.loads((LAB / "fixtures" / "cases.json").read_text())
healthy = service.run(fx["healthy"])
keys = ("ttft_p95_ms", "oom_count", "kv_refusals", "encoder_ms_per_batch", "padded_over_valid",
        "kv_block_waste_share", "device_idle_ms_per_batch")
rows = [{"case": "healthy", "intervention": None, **healthy}]
summary = []
for name, override in fx["cases"].items():
    cfg = {**fx["healthy"], **override}
    incident = service.run(cfg)
    trials = {h: service.run(intervene(h, cfg)) for h in HYPOTHESES}
    rows.append({"case": name, "intervention": None, **incident})
    rows += [{"case": name, "intervention": h, **t} for h, t in trials.items()]
    verdicts = diagnose(healthy, incident, trials)
    matrix = {h: {"signature": signature(h, healthy, incident),
                  "removes_symptom": removes_symptom(healthy, incident, trials[h])} for h in HYPOTHESES}
    summary.append({"case": name, "incident": {k: incident[k] for k in keys},
                    "verdicts": verdicts, "matrix": matrix})
    print(name, "symptom:", {k: incident[k] for k in keys[:3]},
          "-> supported:", [h for h, v in verdicts.items() if v == "supported"])
    for h, m in matrix.items():
        print(f"    {h:18s} signature={m['signature']!s:5s} removes_symptom={m['removes_symptom']}")

path = labkit.write_run(LAB, "diagnosis", rows, {
    "question": "CLM-012: does each hypothesis' signal covary with its intervention and not with others'?",
    "workload": {"cases": list(fx["cases"]), "healthy": fx["healthy"]},
    "aggregated_metrics": {"cases": summary},
    "known_limitations": ["SIMULATED service and allocator; causes were injected as config changes"],
})
print(f"wrote {len(rows)} rows to {path}")
