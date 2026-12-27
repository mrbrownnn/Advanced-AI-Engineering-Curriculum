"""Lab B experiment 1: distance against NFE and wall time on three trained LAB A networks.

    python experiments/run_frontier.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-toy-diffusion")
from common import POINTS, reference, run_cell  # noqa: E402
from distance import sliced_wasserstein  # noqa: E402
from frontier import paired_interval, smallest_steps  # noqa: E402
from network import as_predictor, train  # noqa: E402
from schedules import alpha_bar, cosine_betas, linear_betas  # noqa: E402
from toy import DATA  # noqa: E402

COUNTS, SEEDS, TOLERANCE = (1000, 100, 50, 20, 10, 5, 2), range(4), 0.02
SAMPLERS = {"DDPM (eta 1)": 1.0, "DDIM (eta 0)": 0.0}

floor = [sliced_wasserstein(DATA.sample(POINTS, np.random.default_rng((10, s))), reference(s)) for s in SEEDS]
print(f"noise floor, fresh data against data: {np.mean(floor):.4f} +- {np.std(floor, ddof=1):.4f}")
rows, summary = [], {"noise_floor": floor, "tolerance": TOLERANCE}
for schedule, make, kind in (("linear", linear_betas, "epsilon"), ("cosine", cosine_betas, "epsilon"),
                             ("cosine", cosine_betas, "v_prediction")):
    abar = alpha_bar(make())
    predict = as_predictor(train(DATA, abar, kind)[0])
    for name, eta in SAMPLERS.items():
        cells = {n: run_cell(predict, kind, abar, n, eta, "trailing", SEEDS) for n in COUNTS}
        for n, c in cells.items():
            loss = paired_interval(c["distance"], cells[1000]["distance"])
            rows.append({"schedule": schedule, "target": kind, "sampler": name, **c})
            print(f"{schedule} {kind} {name} NFE {c['nfe']:4d}  {np.median(c['wall_ms_per_batch']):7.1f} ms/batch  distance "
                  f"{np.mean(c['distance']):.4f} +- {np.std(c['distance'], ddof=1):.4f}  against 1000 steps {loss[0]:+.4f} "
                  f"[{loss[1]:+.4f}, {loss[2]:+.4f}]  near a mode {np.mean(c['near_mode']):.2f}", flush=True)
            summary[f"{schedule} / {kind} / {name} / {n}"] = {
                "nfe": c["nfe"], "distance": float(np.mean(c["distance"])), "loss_against_1000": loss,
                "median_ms_per_batch": float(np.median(c["wall_ms_per_batch"]))}
        choice = smallest_steps({n: c["distance"] for n, c in cells.items()}, TOLERANCE)
        summary[f"{schedule} / {kind} / {name} / smallest steps"] = choice
        print(f"  smallest step count within {TOLERANCE}: {choice}")
path = labkit.write_run(LAB, "frontier", rows, {
    "question": "Down to which NFE does each sampler keep the quality of its own 1000-step chain?",
    "workload": {"configuration": f"LAB A networks, {POINTS} samples per seed, trailing spacing"},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired Student t interval over 4 seeds", "confidence_level": 0.95, "intervals": "inside each cell"},
    "known_limitations": ["one trained network per row group: seeds cover sampling, not training",
                          "wall time is this CPU, one thread, one batch of 2000 points",
                          "2-D toy distance; not comparable to any image metric"]})
print(f"wrote {len(rows)} rows to {path}")
