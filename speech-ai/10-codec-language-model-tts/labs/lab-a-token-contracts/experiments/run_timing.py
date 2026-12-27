"""Lab A experiment 2: do step counts predict wall time? Real timing of toy decoders on this CPU.

    python experiments/run_timing.py
"""
import pathlib
import random
import statistics
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from contracts import ar_steps, last_context, load_contracts  # noqa: E402
from timing import (fit_step_cost, measure_step_ms, predict_ar_ms, real_time_factor, signed_error,  # noqa: E402
                    time_generation_ms)
from toy_ar import MODELS, ToyAR  # noqa: E402

PROBES, REPEATS = (30, 200, 500, 900, 1400), 9
NAMES = ("valle_g1", "valle_g2", "valle_g4", "cosyvoice2")
WORKLOADS = [(p, t) for p in (3, 10) for t in (3, 8)]
TOLERANCE = 0.25
clock = time.perf_counter

contracts, _ = load_contracts(LAB / "fixtures" / "contracts.yaml")
models = {name: ToyAR(**spec) for name, spec in MODELS.items()}
jobs = [(contract, prompt, target) for contract in NAMES for prompt, target in WORKLOADS]
random.Random(0).shuffle(jobs)

# Other load on the machine drifts. Probing once at the start would put that drift into the
# prediction error, so probe blocks are spread between the workloads and then averaged.
rows, costs, constant, drift = [], {}, {}, {}
for name, model in models.items():
    blocks, short_runs = [], []
    for i, (contract, prompt, target) in enumerate(jobs):
        if i % 4 == 0:
            blocks.append(measure_step_ms(model, PROBES, REPEATS, clock))
            short_runs.append(time_generation_ms(model, 30, 50, clock) / 50)
        c = contracts[contract]
        steps = ar_steps(c, target)
        start = last_context(c, prompt, target) - (steps - 1)
        measured = time_generation_ms(model, start, steps, clock)
        rows.append({"model": name, "contract": contract, "prompt_s": prompt, "target_s": target, "steps": steps,
                     "start_context": start, "measured_ms": measured, "rtf": real_time_factor(measured, target)})
    costs[name] = fit_step_cost({n: statistics.fmean(b[n] for b in blocks) for n in PROBES})
    constant[name] = statistics.fmean(short_runs)
    totals = [sum(b.values()) for b in blocks]
    drift[name] = max(totals) / min(totals)
for r in rows:
    start, steps, measured = r["start_context"], r["steps"], r["measured_ms"]
    r["err_fitted"] = signed_error(predict_ar_ms(costs[r["model"]], start, steps), measured)
    r["err_constant"] = signed_error(constant[r["model"]] * steps, measured)
    r["err_other_model"] = signed_error(predict_ar_ms(costs["small"], start, steps), measured)

summary = {}
for name in models:
    mine = [r for r in rows if r["model"] == name]
    summary[name] = {"base_ms": costs[name].base_ms, "per_1000_positions_ms": 1000 * costs[name].per_position_ms,
                     "probe_drift": drift[name]}
    for key in ("err_fitted", "err_constant", "err_other_model"):
        errors = [r[key] for r in mine]
        summary[name][key] = {"min": min(errors), "median": statistics.median(errors), "max": max(errors),
                              "within_25pct": sum(abs(e) <= TOLERANCE for e in errors), "of": len(errors)}
    s = summary[name]
    print(f"{name}: step = {s['base_ms']:.3f} ms + {s['per_1000_positions_ms']:.3f} ms per 1000 positions; "
          f"probe blocks differ by up to {s['probe_drift']:.2f}x")
    for key, label in (("err_fitted", "own fit"), ("err_constant", "own constant ms/step"),
                       ("err_other_model", "cost fitted on 'small'")):
        e = s[key]
        print(f"    {label:24s} error {e['min']:+.0%} .. {e['max']:+.0%} (median {e['median']:+.0%}), "
              f"{e['within_25pct']}/{e['of']} within 25%")
path = labkit.write_run(LAB, "timing", rows, {
    "question": "Does AR step count predict wall time within 25% once step cost is fitted against context?",
    "workload": {"configuration": f"toy decoders {MODELS}; probes {PROBES} x {REPEATS}; one run per workload"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy random-weight decoders in NumPy, not a speech model", "prefill and NAR passes not timed",
                          "wall times depend on other load on this machine"]})
print(f"wrote {len(rows)} rows to {path}")
