"""Lab A experiment: naive share vs IPW vs truth, over many seeded windows (SYNTHETIC).

    python experiments/run_nonresponse.py
    LAB_IMPL=solution python experiments/run_nonresponse.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import estimator as est  # noqa: E402
import ledger  # noqa: E402
from sim import STRATA, Config, draw_counts, draw_logs  # noqa: E402

MARGIN, SEEDS, N, BOOT = 0.03, 100, 100_000, 300
base = Config()
cells = {"base": base, "prominence x2": replace(base, prominence=2.0),
         "arm 5%": replace(base, prompt_fraction=0.05)}
for g in (0.2, 0.4, 0.8):
    cells[f"gamma {g}"] = replace(base, gamma=g)
for a in (0.9, 1.0):
    cells[f"gamma 0.8, answer {a}"] = replace(base, gamma=0.8, prompt_answer=a)

rows, summary = [], {}
for name, cfg in cells.items():
    mine = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        c = draw_counts(cfg, N, rng)
        lo, hi = est.bootstrap_ci(c, BOOT, rng)
        mine.append({"cell": name, "seed": seed, "truth": cfg.true_share(),
                     "naive": est.naive_share(c), "ipw": est.ipw_estimate(c), "lo": lo, "hi": hi})
    rows += mine
    t = cfg.true_share()
    summary[name] = {
        "truth": round(t, 4),
        "naive_bias": round(float(np.mean([r["naive"] for r in mine])) - t, 4),
        "ipw_bias": round(float(np.mean([r["ipw"] for r in mine])) - t, 4),
        "coverage": float(np.mean([r["lo"] <= t <= r["hi"] for r in mine])),
        "half_width": round(float(np.mean([(r["hi"] - r["lo"]) / 2 for r in mine])), 4),
        "ipw_misses_margin": float(np.mean([abs(r["ipw"] - t) > MARGIN for r in mine])),
    }
    print(name, summary[name])

exps, evs, truth = draw_logs(base, 20_000, np.random.default_rng(0))
final = ledger.build_ledger(exps, evs, float("inf"))
logs = {"missing_at_close": {str(h): round(ledger.missing_at_close(exps, evs, h), 4)
                             for h in (168, 171, 180, 192)},
        "regen_gap": {s: round(ledger.regen_gap(final, truth, s), 4) for s in STRATA},
        "rates": ledger.rates(len(final), sum(r.thumb == "up" for r in final),
                              sum(r.thumb == "down" for r in final))}
print(logs)
path = labkit.write_run(LAB, "nonresponse", rows, {
    "question": "When does IPW from a randomized arm recover the satisfied share?",
    "workload": {"configuration": f"{SEEDS} windows of {N} exposures per cell; margin {MARGIN}"},
    "aggregated_metrics": {"cells": summary, "ledger": logs},
    "confidence": {"method": "percentile bootstrap over exposures", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["synthetic simulator; dependence on hidden severity is an assumed model"],
})
print(f"wrote {len(rows)} rows to {path}")
