"""LAB A experiment: change one cause at a time and reconcile each cohort.

Writes results/<stamp>-ledger/{raw.jsonl,result.yaml}. All prices are synthetic.
    python experiments/run_ledger.py
    LAB_IMPL=solution python experiments/run_ledger.py
"""
import pathlib
import sys
from dataclasses import replace
from decimal import Decimal as D

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from ledger import Ledger  # noqa: E402
from reconcile import economics, reconcile  # noqa: E402
from workload import CLEAN, LATENCY_SLO_S, Knobs, make_workload  # noqa: E402

BASE = Knobs()
SWEEP = {
    "clean_no_retry": CLEAN,
    "base": BASE,
    "cap1": replace(BASE, retry_cap=1),
    "cap5": replace(BASE, retry_cap=5),
    "correlated_0.8": replace(BASE, correlation=0.8),
    "correlated_0.8_cap5": replace(BASE, correlation=0.8, retry_cap=5),
    "reject_0.30": replace(BASE, rejection_rate=0.30),
    "partial_unrecorded": replace(BASE, partial_share=1.0, partial_recorded=0.0),
    "partial_recorded": replace(BASE, partial_share=1.0, partial_recorded=1.0),
    "unpriced_0.30": replace(BASE, unpriced_share=0.30),
    "discount_0.60_not_in_map": replace(CLEAN, contract_discount=D("0.60")),
    "discount_0.60_with_failures": replace(BASE, contract_discount=D("0.60")),
}

rows = []
for name, knobs in SWEEP.items():
    w = make_workload(knobs)
    led = Ledger(LATENCY_SLO_S)
    for t in w.tasks:
        led.offer(t)
    for a in w.attempts:
        led.record(a)
    rec = reconcile(led, w.invoice, w.price_map)
    e = economics(led, rec)
    row = {"case": name, **led.counts(), "billed_attempts": rec.billed_attempts,
           "gateway_usd": str(rec.gateway_total), "invoice_usd": str(rec.invoice_total),
           "residual_usd": str(rec.residual), "unexplained_usd": str(rec.unexplained),
           "join_completeness": rec.join_completeness,
           "by_cause_usd": {k: str(v) for k, v in rec.by_cause.items()},
           **{k: None if v is None else float(v) for k, v in e.items()}}
    rows.append(row)
    print(f"{name:28s} attempts={row['attempts']:5d} success={row['success']:5d} "
          f"per_call_gateway={row['per_call_gateway']:.6f} per_success={row['per_success']:.6f} "
          f"residual={float(rec.residual):+.4f} unexplained={float(rec.unexplained):+.4f}")

path = labkit.write_run(LAB, "ledger", rows, {
    "question": "When does reconciled cost per successful task exceed per-call gateway cost, "
                "and can every cent of the residual be explained?",
    "workload": {"configuration": "synthetic, seed 22, 2000 offered tasks, one knob changed per case"},
    "aggregated_metrics": {r["case"]: {"per_call_gateway": r["per_call_gateway"],
                                       "per_success": r["per_success"],
                                       "residual_usd": r["residual_usd"]} for r in rows},
    "known_limitations": ["synthetic prices and traffic", "gateway is a model of the Lesson 22.3 description"],
})
print(f"wrote {len(rows)} rows to {path}")
