"""Lab D experiment 1 (confirmatory): capacity, forgetting, and gate decisions.

Learning rate, epochs, suites, and margins are fixed in common.py before any run.

    python experiments/run_confirmatory.py
"""
from common import EPOCHS, LAB, LR, MARGINS, SUITES, adapt, evaluate, kl_to_base, labkit, line, toylm  # isort: skip
from dataclasses import asdict

import numpy as np
from gate import items_needed, release_decision

QV, ALL, SEEDS = ("q_proj", "v_proj"), toylm.ALL_LINEAR, (0, 1, 2)
SETTINGS = {"q,v r=2": (QV, 2), "q,v r=16": (QV, 16), "all r=2": (ALL, 2), "all r=16": (ALL, 16), "full": None}
CELLS = [(name, 0) for name in SETTINGS] + [("all r=16", 125), ("full", 125), ("full", 1000)]
rows, table = [], {}
for name, n_replay in CELLS:
    cell = f"{name}, replay {n_replay}"
    runs = []
    for seed in SEEDS:
        model = adapt(SETTINGS[name], seed, n_replay)
        deltas, gate = evaluate(model)
        runs.append((seed, gate))
        rows.append({"setting": name, "replay": n_replay, "seed": seed, "gate": gate, "kl_to_base": kl_to_base(model),
                     "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                     **{s: asdict(d) for s, d in deltas.items()}})
        print(f"{cell:20s} seed {seed}: {line(deltas, gate)}")
    mine = rows[-len(SEEDS):]
    table[cell] = {"params": mine[0]["trainable_params"], "decision": release_decision(runs),
                   "runs_passing": sum(g["pass"] for _, g in runs), "kl_to_base": float(np.mean([r["kl_to_base"] for r in mine])),
                   **{s: float(np.mean([r[s]["estimate"] for r in mine])) for s in SUITES}}
print(f"\n{'setting':20s} {'params':>7s} {'target':>7s} {'general':>8s} {'safety':>7s} {'border':>7s} {'KL':>6s}  passing  decision")
for cell, t in table.items():
    print(f"{cell:20s} {t['params']:7d} {100 * t['target']:+7.1f} {100 * t['general']:+8.1f} {100 * t['safety']:+7.1f} "
          f"{100 * t['borderline']:+7.1f} {t['kl_to_base']:6.2f}  {t['runs_passing']}/{len(SEEDS)}      {t['decision']}")
print(f"items needed for a {MARGINS.safety:.0%} safety margin when 1.5% of items get worse and 0.5% better: "
      f"{items_needed(0.015, 0.005, MARGINS.safety)}")
path = labkit.write_run(LAB, "confirmatory", rows, {
    "question": "Do higher-capacity updates gain more on target and lose more elsewhere, and do runs disagree on the gate?",
    "workload": {"configuration": f"lr {LR}, {EPOCHS} epochs, 500 target records; suite sizes { {s: len(x) for s, x in SUITES.items()} }"},
    "aggregated_metrics": {"table": table, "margins": asdict(MARGINS)},
    "confidence": {"method": "paired Wald interval per training run", "confidence_level": 0.95, "intervals": "in raw rows"},
    "known_limitations": ["a toy model forgets far more easily than a large one", "one learning rate for all settings",
                          "safety is a synthetic refusal rule", "three training seeds"]})
print(f"wrote {len(rows)} rows to {path}")
