"""Lab A experiment: naive row scoring against the contract, over seeded synthetic worlds.

    python experiments/run_coverage.py
    LAB_IMPL=solution python experiments/run_coverage.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import worlda  # noqa: E402
from dataset import build_manifest  # noqa: E402
from estimate import cell_key, effects, slice_gate, weighted_interval  # noqa: E402

SEEDS = range(100)
SCENARIOS = {
    # the sample is what the contract worries about: oversampled cells, correlated users
    "stressed": {},
    # control: sample shares equal target shares, no user effect, nothing missing
    "control": {"sample_shares": (0.6, 0.2, 0.1, 0.1), "user_sd": 0.0, "miss_b": 0.0},
}
C = worlda.contract()


def naive(items, requests=()):
    """Success-only, unweighted, rows as independent, every exclusion request obeyed."""
    dropped = {r["item_id"] for r in requests}
    d = np.array([i.outcome_b - i.outcome_a for i in items
                  if i.item_id not in dropped
                  and i.outcome_a is not None and i.outcome_b is not None], float)
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def controlled(world, seed):
    m = build_manifest(world.items, C, worlda.AS_OF_DAY, worlda.RESULTS_DAY, world.exclusion_requests)
    keep = set(m["included"])
    items = [i for i in world.items if i.item_id in keep]
    d = effects(items)
    cells = np.array([cell_key(i.tags) for i in items])
    users = np.array([i.user_id for i in items])
    est = weighted_interval(d, cells, users, C["target_shares"], seed, n_boot=1000)
    n_mask = np.array(["N" in i.tags for i in items])
    success_b = np.array([i.outcome_b or 0 for i in items], float)
    gate = slice_gate(success_b, users, n_mask, C["thresholds"]["critical_floor"])
    return est, gate, m


rows, summary = [], {}
for name, kw in SCENARIOS.items():
    stats_ = []
    for seed in SEEDS:
        w = worlda.generate(seed, **kw)
        n_est, n_lo, n_hi = naive(w.items)
        (c_est, c_lo, c_hi), gate, _ = controlled(w, seed)
        r = {"scenario": name, "seed": seed, "true": w.true_effect,
             "naive": n_est, "naive_low": n_lo, "naive_high": n_hi,
             "contract": c_est, "contract_low": c_lo, "contract_high": c_hi,
             "critical_N_state": gate["state"]}
        rows.append(r)
        stats_.append(r)
    col = {k: np.array([r[k] for r in stats_]) for k in stats_[0] if k not in ("scenario", "critical_N_state")}
    summary[name] = {
        "ranking_differs": float(np.mean(np.sign(col["naive"]) != np.sign(col["contract"]))),
        "naive_wrong_sign": float(np.mean(np.sign(col["naive"]) != np.sign(col["true"]))),
        "contract_wrong_sign": float(np.mean(np.sign(col["contract"]) != np.sign(col["true"]))),
        "naive_mean_abs_error": float(np.mean(abs(col["naive"] - col["true"]))),
        "contract_mean_abs_error": float(np.mean(abs(col["contract"] - col["true"]))),
        "naive_coverage": float(np.mean((col["naive_low"] <= col["true"]) & (col["true"] <= col["naive_high"]))),
        "contract_coverage": float(np.mean((col["contract_low"] <= col["true"]) & (col["true"] <= col["contract_high"]))),
        "width_ratio": float(np.mean((col["contract_high"] - col["contract_low"]) / (col["naive_high"] - col["naive_low"]))),
    }
    print(name, {k: round(v, 3) for k, v in summary[name].items()})

faults = {}
for fault in worlda.FAULTS:
    shift_n, shift_c = [], []
    for seed in range(20):
        w = worlda.generate(seed)
        bad = worlda.inject(w, fault, seed)
        shift_n.append(naive(bad.items, bad.exclusion_requests)[0] - naive(w.items)[0])
        shift_c.append(controlled(bad, seed)[0][0] - controlled(w, seed)[0][0])
        rows.append({"scenario": "fault", "fault": fault, "seed": seed,
                     "naive_shift": shift_n[-1], "contract_shift": shift_c[-1]})
    faults[fault] = {"naive_shift": float(np.mean(shift_n)), "contract_shift": float(np.mean(shift_c))}
    print(fault, {k: round(v, 4) for k, v in faults[fault].items()})

path = labkit.write_run(LAB, "coverage", rows, {
    "question": "Does the contract change the ranking or the uncertainty against naive row scoring, "
                "and which injected faults survive it?",
    "workload": {"configuration": "synthetic users/items; 100 seeds per scenario; 20 per fault"},
    "aggregated_metrics": {"scenarios": summary, "faults": faults},
    "confidence": {"method": "percentile bootstrap over users within cell", "confidence_level": 0.95,
                   "intervals": {}},
    "known_limitations": ["synthetic data; rates depend on the generator parameters"],
})
print(f"wrote {path}")
