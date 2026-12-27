"""Lab A experiment 1: sample quality against NFE for Euler and Heun.

Three networks (training seeds 0-2) and the exact field, which has solver error but no
training error. Real training and sampling of a toy model, about 30 s on one CPU thread.

    python experiments/run_frontier.py
"""
import pathlib
import sys
import time

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import svg  # noqa: E402
from flow import cfm_loss  # noqa: E402
from solvers import euler, heun, steps_for_nfe, time_grid  # noqa: E402
from toy import (Counted, exact_field, fit, independent_batches, rng, sample_data, sample_noise,  # noqa: E402
                 sliced_w2)

torch.set_num_threads(1)
SEEDS, STEPS, BATCH, SAMPLES = (0, 1, 2), 2400, 256, 8000
BUDGETS, SHIFTS = (1, 2, 4, 6, 8, 16, 32), (1.0, 3.0)
SOLVERS = {"euler": euler, "heun": heun}

held_out = sample_data(SAMPLES, rng(900))
floor = [sliced_w2(held_out, sample_data(SAMPLES, rng(901 + i))) for i in range(10)]
rows = [{"kind": "floor", "sliced_w2": f} for f in floor]
fields = {"exact": exact_field}
for seed in SEEDS:
    fields[f"net{seed}"], losses = fit(cfm_loss, independent_batches(BATCH, seed), STEPS, seed)
    rows += [{"kind": "loss", "field": f"net{seed}", "step": i, "loss": sum(losses[i:i + 50]) / 50}
             for i in range(0, STEPS, 50)]

for name, field in fields.items():
    z = sample_noise(SAMPLES, rng(500))                 # the same noise for every cell: a paired comparison
    limit = heun(field, z, time_grid(100))[-1]          # this field with almost no solver error
    rows.append({"kind": "limit", "field": name, "sliced_w2": sliced_w2(limit, held_out)})
    for shift in SHIFTS:
        for solver, run in SOLVERS.items():
            for nfe in BUDGETS:
                try:
                    grid = time_grid(steps_for_nfe(solver, nfe), shift)
                except ValueError:
                    continue                            # this solver cannot spend this budget
                counted = Counted(field)
                start = time.perf_counter()
                x = run(counted, z, grid)[-1]
                seconds = time.perf_counter() - start
                assert counted.nfe == nfe, f"{solver} used {counted.nfe} evaluations, budget {nfe}"
                rows.append({"kind": "cell", "field": name, "shift": shift, "solver": solver, "nfe": nfe,
                             "grid": grid, "sliced_w2": sliced_w2(x, held_out),
                             "solver_error": float((x - limit).square().sum(1).mean().sqrt()),
                             "us_per_sample": seconds / SAMPLES * 1e6})

cells = {(r["field"], r["shift"], r["solver"], r["nfe"]): r for r in rows if r["kind"] == "cell"}
nets = [f"net{s}" for s in SEEDS]
print(f"floor: two fresh target samples are {min(floor):.3f} to {max(floor):.3f} apart")
print("limit (100 Heun steps):", {r["field"]: round(r["sliced_w2"], 3) for r in rows if r["kind"] == "limit"})
table = {}
for metric in ("sliced_w2", "solver_error"):
    print(f"\n{metric}; exact field | networks: mean [min, max] over {len(SEEDS)} training seeds")
    for shift in SHIFTS:
        for solver in SOLVERS:
            for nfe in BUDGETS:
                if ("exact", shift, solver, nfe) not in cells:
                    continue
                v = [cells[n, shift, solver, nfe][metric] for n in nets]
                exact = cells["exact", shift, solver, nfe][metric]
                table[f"{metric} / shift {shift:g} / {solver} / nfe {nfe}"] = {
                    "exact": exact, "nets_mean": sum(v) / len(v), "nets_min": min(v), "nets_max": max(v)}
                print(f"  shift {shift:g} {solver:5s} NFE {nfe:2d}  {exact:.3f} | {sum(v) / len(v):.3f} [{min(v):.3f}, {max(v):.3f}]")

# How far do paths bend? Path length over straight-line distance; 1 means a straight line.
z = sample_noise(1000, rng(501))
states = torch.stack(euler(fields["net0"], z, time_grid(32)))
length = (states[1:] - states[:-1]).norm(dim=2).sum(0)
bend = (length / (states[-1] - states[0]).norm(dim=1)).quantile(torch.tensor([0.5, 0.95])).tolist()
print(f"\npath length / straight distance: median {bend[0]:.3f}, 95th percentile {bend[1]:.3f}")

path = labkit.write_run(LAB, "frontier", rows, {
    "question": "At equal NFE, when does Heun beat Euler, and how fast does quality fall at low NFE?",
    "workload": {"configuration": f"eight Gaussians; {STEPS} training steps, batch {BATCH}, {SAMPLES} samples per cell"},
    "aggregated_metrics": {"table": table, "floor": floor, "bend_median_p95": bend},
    "confidence": {"method": "range over training seeds", "confidence_level": None, "intervals": "inside table"},
    "known_limitations": ["2-D toy target and a small network; not evidence about image models",
                          "wall time is for one CPU thread on a shared machine"]})
svg.draw(path / "trajectories.svg", states[:, :120].transpose(0, 1).tolist(), held_out[:1500].tolist())
print(f"wrote {len(rows)} rows and trajectories.svg to {path}")
