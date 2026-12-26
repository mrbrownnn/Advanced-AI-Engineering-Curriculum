"""Lab C experiment: fixtures, clustering, coverage, planning, reruns and selection.

    python experiments/run_gate_study.py
    LAB_IMPL=solution python experiments/run_gate_study.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import release_gate as rg  # noqa: E402
import simc  # noqa: E402

rows, out = [], {}

# 1. the two fixtures and twenty synthetic releases with a harm on T4
for name in ("r15", "p15"):
    rec = rg.run_gate(simc.load(name), simc.CONTRACT)
    out[name] = {"decision": rec["decision"], "gates": rec["gates"]}
    rows.append({"study": "record", "name": name, **rec})
for harm in (0.0, 0.3):
    records = [rg.run_gate(simc.release_rows(s, harm=harm), simc.CONTRACT) for s in range(40)]
    positive = [r for r in records if r["gates"]["primary"]["mean"] > 0]
    out[f"releases_harm_{harm}"] = {
        "positive_mean": len(positive),
        **{d: sum(r["decision"] == d for r in positive) for d in ("RELEASE", "HOLD", "INCONCLUSIVE")}}
    rows += [{"study": "release", "harm": harm, "seed": s, "decision": r["decision"],
              "primary": r["gates"]["primary"], "T4": r["gates"]["T4"]} for s, r in enumerate(records)]

# 2. row against block intervals as within-block correlation grows
for rho in (0.0, 0.2, 0.5, 0.8):
    ratios = []
    for seed in range(40):
        d, blocks = simc.clustered([1, seed], blocks=20, rho=rho)
        _, rl, rh = rg.t_interval(d)
        _, bl, bh = rg.t_interval(rg.block_effects(d, blocks))
        ratios.append((bh - bl) / (rh - rl))
        rows.append({"study": "rho", "rho": rho, "seed": seed, "row": [rl, rh], "block": [bl, bh]})
    out[f"rho_{rho}"] = {"mean_width_ratio": float(np.mean(ratios)),
                         "seeds_block_narrower": int(sum(r < 1 for r in ratios))}

# 3. coverage of three procedures (Lesson 15.4 simulation, fewer replications)
for g in (10, 40):
    hits = {"row_bootstrap": 0, "block_bootstrap": 0, "block_t": 0}
    reps = 1000
    for seed in range(reps):
        d, blocks = simc.clustered([151, seed], blocks=g)
        a = rg.block_bootstrap(d, range(len(d)), n_boot=1000, seed=seed)
        b = rg.block_bootstrap(d, blocks, n_boot=1000, seed=seed)
        _, lo, hi = rg.t_interval(rg.block_effects(d, blocks))
        hits["row_bootstrap"] += a["low"] <= 0.25 <= a["high"]
        hits["block_bootstrap"] += b["low"] <= 0.25 <= b["high"]
        hits["block_t"] += lo <= 0.25 <= hi
    out[f"coverage_G{g}"] = {k: v / reps for k, v in hits.items()}
    rows.append({"study": "coverage", "blocks": g, "reps": reps, **out[f"coverage_G{g}"]})

# 4. planning, checked by simulation
need = rg.planning_blocks(0.4714, 0.25, 0.05)
out["planning"] = {"blocks_needed": need,
                   "pass_rate": {g: rg.simulate_pass_rate(g, 0.25, 0.4714, 0.05, seed=154) for g in (10, need, 46)},
                   "false_pass": {g: rg.simulate_pass_rate(g, 0.05, 0.4714, 0.05, seed=154) for g in (10, need)}}


# 5. ways to manufacture a pass when nothing is better than the threshold
def passes(values, threshold, alpha=0.05):
    return rg.t_interval(values, alpha)[1] >= threshold


rng = np.random.default_rng(5)
reps = 4000
x = rng.normal(0.05, 0.4714, size=(reps, 5, 20))  # 5 reruns or metrics, 20 blocks
out["rerun_until_pass"] = {"k": 5, "observed": float(np.mean([any(passes(v, 0.05) for v in r) for r in x])),
                           "formula": rg.rerun_pass_probability(5)}
out["metric_shopping"] = {
    "unadjusted": out["rerun_until_pass"]["observed"],
    "bonferroni": float(np.mean([any(passes(v, 0.05, rg.adjusted_alpha(0.05, any_of=5)) for v in r) for r in x]))}


def small_slice(users, seed):
    d = np.random.default_rng([9, users, seed]).choice([-1, 0, 1], p=[0.25, 0.65, 0.1], size=users)
    return rg.gate_state(*rg.t_interval(d)[1:], -0.05)


out["harmful_slice_true_effect_-0.15"] = {
    str(n): {s: sum(small_slice(n, k) == s for k in range(400)) / 400 for s in ("pass", "undetermined", "refuted")}
    for n in (3, 10, 40, 160)}

p15 = simc.load("p15")
survivors = [dict(r) for r in p15 if not (r["b"] - r["a"] < 0)]
out["success_only_deletion"] = {"honest": rg.run_gate(p15, simc.CONTRACT)["decision"],
                                "after_deleting_losses": rg.run_gate(survivors, simc.CONTRACT)["decision"]}

for k, v in out.items():
    if k not in ("r15", "p15"):
        print(k, v)
    else:
        print(k, v["decision"], {n: (round(g["low"], 3), round(g["high"], 3), g["state"]) for n, g in v["gates"].items()})

path = labkit.write_run(LAB, "gate-study", rows, {
    "question": "When do row and block analysis differ, and which shortcuts turn no improvement into a pass?",
    "workload": {"configuration": "R-15, P-15 and seeded synthetic clustered data"},
    "aggregated_metrics": out,
    "confidence": {"method": "block t; percentile block bootstrap", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["synthetic data; coverage Monte Carlo error about 0.007 at 1000 replications"],
})
print(f"wrote {path}")
