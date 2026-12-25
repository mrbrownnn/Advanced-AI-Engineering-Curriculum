"""Lab D experiment: inject faults into simulated experiments and audit them (SYNTHETIC).

    python experiments/run_audit.py
    LAB_IMPL=solution python experiments/run_audit.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import abtest as ab  # noqa: E402
import sim  # noqa: E402

rows, summary = [], {}
THRESHOLD, W = 0.001, (0.5, 0.5)


def rng(s):
    return np.random.default_rng(s)


# 1. arm loss: does SRM fire, and what would the effect have said?
for loss in (0.0, 0.005, 0.02, 0.05):
    ps, effects = [], []
    for s in range(100):
        data = sim.experiment(20_000, rng(s), loss=loss)
        ps.append(ab.srm(np.bincount(data[3], minlength=2), W)[1])
        effects.append(ab.cuped(*data).effect)
        rows.append({"part": "srm", "loss": loss, "seed": s, "p": ps[-1], "effect": effects[-1]})
    summary[f"loss={loss}"] = {"srm_alarm_rate": float(np.mean(np.array(ps) < THRESHOLD)),
                               "mean_effect_true_0": round(float(np.mean(effects)), 3)}

# 2. daily looks at a healthy test
looks = [sim.daily_counts(2000, 14, rng(s)) for s in range(1000)]
for corrected in (False, True):
    for alpha in (0.05, THRESHOLD):
        summary[f"peek alpha={alpha} corrected={corrected}"] = {"false_alarm_rate": float(np.mean(
            [ab.first_srm_alarm(c, W, alpha, corrected) is not None for c in looks]))}

# 3. size on CUPED, then run: realized power
DELTA, SIGMA = 0.4, 4.0
for name, kw, factor in (("informative", {}, ab.variance_factor(0.6)),
                         ("coverage 0.7", {"coverage": 0.7}, ab.variance_factor(0.6, 0.7)),
                         ("constant covariate", {"constant_covariate": True}, ab.variance_factor(0.6))):
    n = ab.sample_size(SIGMA ** 2, DELTA, factor)
    out = [ab.cuped(*sim.experiment(n, rng(s), tau=DELTA, **kw)) for s in range(600)]
    summary[f"power {name}"] = {"n_per_arm": n, "realized_power": round(float(np.mean([e.lo > 0 for e in out])), 3),
                                "mean_theta": round(float(np.mean([e.theta for e in out])), 2),
                                "mean_se": round(float(np.mean([e.se for e in out])), 4)}

# 4. novelty
y, day, arm = sim.novelty(4000, 14, rng(1))
summary["effect by day"] = [round(float(v), 3) for v in ab.effect_by_day(y, day, arm)]

# 5. approval against correctness
for s_name, kw in (("sycophantic", {}), ("unchanged", {"agree_treatment": 0.2})):
    up, correct, arm = sim.approval_trade(20_000, rng(2), **kw)
    has = np.ones(arm.size, bool)
    flat = np.zeros(arm.size)
    primary, guard = ab.cuped(up, flat, has, arm), ab.cuped(correct, flat, has, arm)
    p = ab.srm(np.bincount(arm), W)[1]
    summary[f"release {s_name}"] = {
        "approval_effect": round(primary.effect, 4), "correct_effect": round(guard.effect, 4),
        "approval_only": ab.decide(p, THRESHOLD, primary, {}),
        "with_guardrail": ab.decide(p, THRESHOLD, primary, {"correct": (guard, 0.01)})}

# 6. shared cache: user versus pool randomization
for kappa in (-0.3, 0.0):
    for design in ("user", "pool"):
        est = []
        for s in range(200):
            y, pool, arm = sim.shared_cache(60, 100, rng(s), design=design, kappa=kappa)
            # under user assignment each (pool, arm) pair is its own cluster
            est.append(ab.cluster_diff(y, pool * 2 + arm, arm))
        e = np.array(est)
        summary[f"cache kappa={kappa} {design}"] = {"mean_effect": round(float(e[:, 0].mean()), 3),
                                                    "mean_se": round(float(e[:, 1].mean()), 3)}

# 7. trust panel and the streaming design check
for p_accept in (0.4, 0.7):
    summary[f"overreliance accept_wrong={p_accept}"] = round(
        ab.overreliance(*sim.trust_panel(2000, rng(3), accept_wrong=p_accept)), 3)
block = sim.timings(5000, rng(4), streaming=False)[1]
for extra in (0.0, 600.0):
    total = sim.timings(5000, rng(5), streaming=True, extra_ms=extra)[1]
    summary[f"streaming extra_ms={extra} matched"] = ab.end_to_end_matched(block, total, 200)

for k, v in summary.items():
    print(k, v)
path = labkit.write_run(LAB, "audit", rows, {
    "question": "Which injected experiment faults does the audit catch, and at what false-alarm rate?",
    "workload": {"configuration": "simulated user-randomized A/B tests with injected faults"},
    "aggregated_metrics": {"cells": summary},
    "known_limitations": ["synthetic effects and interference; not evidence about real users",
                          "Bonferroni is a conservative stand-in for sequential analysis"],
})
print(f"wrote {len(rows)} rows to {path}")
