"""Lab A experiment 2: break one contract at a time.

Each break runs on a perfect denoiser (exact arithmetic, no training) and on a trained network.
A fault that appears in both comes from the contract, not from training quality.

    python experiments/run_breaks.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from common import baselines, measure, replicate, show  # noqa: E402
from contract import mismatches  # noqa: E402
from network import as_predictor, train  # noqa: E402
from reverse import reverse_chain  # noqa: E402
from schedules import alpha_bar, cosine_betas, linear_betas  # noqa: E402
from toy import DATA, exact_predictor, text_scatter  # noqa: E402

BETAS = {"linear": linear_betas(), "cosine": cosine_betas()}
TRAINED = {"num_train_timesteps": 1000, "beta_schedule": "linear", "prediction_type": "epsilon", "data_range": (-1, 1)}
MATCHED = {**TRAINED, "first_timestep": 999}
BREAKS = {
    "matching contracts": {},
    "sample with the cosine schedule": {"beta_schedule": "cosine"},
    "read the output as v": {"prediction_type": "v_prediction"},
    "read the output as x0": {"prediction_type": "sample"},
    "start at step 700": {"first_timestep": 699},
    "start at step 300": {"first_timestep": 299},
}
RAW = DATA.scaled(127.5, 127.5)          # the same points, stored as 0..255 pixel values
abar = alpha_bar(BETAS["linear"])
models = {"perfect": exact_predictor(DATA, abar), "trained": as_predictor(train(DATA, abar, "epsilon")[0])}
raw_models = {"perfect": exact_predictor(RAW, abar), "trained": as_predictor(train(RAW, abar, "epsilon")[0])}

rows, summary = [], baselines()
for name, m in summary.items():
    show(name, m)


def record(cell, model, x, guard):
    m = measure(x)
    show(f"{model}: {cell}", m)
    summary[f"{model}: {cell}"] = {**m, "guard": guard}
    rows.append({"model": model, "break": cell, "guard": guard, **m, "first_200_samples": x[:200].round(3).tolist()})


for model, predict in models.items():
    for cell, change in BREAKS.items():
        cfg = {**MATCHED, **change}
        x = replicate(lambda n, rng: reverse_chain(predict, BETAS[cfg["beta_schedule"]], cfg["prediction_type"],
                                                   n, rng, start=cfg["first_timestep"]))
        record(cell, model, x, mismatches(TRAINED, cfg))
        if model == "trained" and cell in ("matching contracts", "read the output as v"):
            print(text_scatter(x[:2000]))
    x = replicate(lambda n, rng: reverse_chain(raw_models[model], BETAS["linear"], "epsilon", n, rng)) / 127.5 - 1
    record("trained on 0..255 data", model, x, mismatches({**TRAINED, "data_range": (0, 255)}, MATCHED))
for r in rows[:len(rows) // 2]:
    print(f"guard for {r['break']:35s} {r['guard'] or 'passes'}")
path = labkit.write_run(LAB, "breaks", rows, {
    "question": "Does each contract mismatch shift location or spread by the same amount every time?",
    "workload": {"configuration": "linear schedule, epsilon target, T=1000; one field changed per cell"},
    "aggregated_metrics": summary,
    "confidence": {"method": "sd over 3 sampling replicates of 2000 points", "confidence_level": None, "intervals": {}},
    "known_limitations": ["one training seed", "no clipping of x0; many real samplers clip, which hides large errors",
                          "2-D toy data: location and spread stand in for brightness and contrast"]})
print(f"wrote {len(rows)} rows to {path}")
