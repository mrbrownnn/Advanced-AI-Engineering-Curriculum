"""Lab A experiment 1: the contract table. Exact arithmetic, no timing.

    python experiments/run_contracts.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from contracts import ar_steps, bit_rate, flat_passes, last_context, load_contracts, nar_passes  # noqa: E402

contracts, _ = load_contracts(LAB / "fixtures" / "contracts.yaml")
rows = []
for name, c in contracts.items():
    for prompt in (3, 10):
        for target in (4, 10, 30):
            rows.append({"contract": name, "prompt_s": prompt, "target_s": target, "ar_steps": ar_steps(c, target),
                         "nar_passes": nar_passes(c), "flat_passes": flat_passes(c, target),
                         "last_context": last_context(c, prompt, target), "bit_rate": bit_rate(c)})
for r in rows:
    if r["target_s"] == 10:
        rate = "continuous" if r["bit_rate"] is None else f"{r['bit_rate']:.1f} bit/s"
        print(f"{r['contract']:11s} prompt {r['prompt_s']:2d} s, target 10 s: AR {r['ar_steps']:4d}  NAR {r['nar_passes']}"
              f"  flat {r['flat_passes']:5d}  last context {r['last_context']:5d}  {rate}")
path = labkit.write_run(LAB, "contracts", rows, {
    "question": "How do token contracts change AR steps, NAR passes, context and bit rate?",
    "workload": {"configuration": "fixtures/contracts.yaml; text tokens not counted"},
    "aggregated_metrics": {"ar_steps_10s": {r["contract"]: r["ar_steps"] for r in rows if r["target_s"] == 10}},
    "known_limitations": ["counts only; a count is not a time and a bit rate is not a quality"]})
print(f"wrote {len(rows)} rows to {path}")
