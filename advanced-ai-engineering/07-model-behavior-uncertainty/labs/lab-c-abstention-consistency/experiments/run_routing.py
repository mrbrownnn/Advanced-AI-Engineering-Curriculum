"""Lab C experiment: compare routing signals, then freeze one threshold per signal.

    python experiments/run_routing.py

Thresholds are chosen on the selection split and reported on the test split. The
labels come from the simulated world, never from the samples. AUROC comes from
your Lab B metrics.py, so finish that function first.
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402
import make_generations as mg  # noqa: E402

labkit.use_impl(LAB, "lab-b-calibration-under-shift")
import routing as rt  # noqa: E402
import uncertainty as un  # noqa: E402
from metrics import auroc, brier  # noqa: E402

N, M, CAPACITY = 1500, 10, 0.5
COSTS = {"gain": 1.0, "harm": 4.0, "fallback_cost": 0.3, "fallback_success": 0.9, "fallback_fail_cost": 1.0}
# Model calls per question, counting the delivered answer. Clustering calls are not counted.
CALLS = {"likelihood": 1, "p_true": 2, "surface": 1 + M, "loose": 1 + M, "semantic": 1 + M, "audited": 1 + M}


def judges(aliases):
    def norm(s):
        return un.normalize(s, mg.CARRIERS, aliases)

    def loose(a, b):
        """Equivalent when the normalized word sets overlap by at least half."""
        x, y = set(norm(a).split()), set(norm(b).split())
        return len(x & y) / len(x | y) >= 0.5
    return {"surface": lambda a, b: a == b, "loose": loose, "semantic": lambda a, b: norm(a) == norm(b)}


def signals(questions, aliases):
    """Signal name -> array where higher means more trusted, plus the judge audit."""
    out = {"likelihood": [q["loglik"] for q in questions], "p_true": [q["p_true"] for q in questions]}
    audit = {}
    for name, judge in judges(aliases).items():
        cl = [un.cluster(q["samples"], judge) for q in questions]
        out[name] = [-un.cluster_entropy(c) for c in cl]
        errs = [un.audit_clusters(c, q["gold"]) for c, q in zip(cl, questions)]
        audit[name] = {k: sum(e[k] for e in errs) for k in ("split", "merge")}
    out["audited"] = [-un.cluster_entropy(un.cluster(q["gold"], lambda a, b: a == b)) for q in questions]
    return {k: np.array(v) for k, v in out.items()}, audit


def load(seed, m=M, temp=1.0):
    qs, al = mg.make(N, m, seed, temp)
    s, audit = signals(qs, al)
    return qs, np.array([q["label"] for q in qs]), np.array([q["kind"] for q in qs]), s, audit


_, y_sel, _, s_sel, _ = load(100)
qs, y, kind, s, audit = load(200)
rows, points = [], {}
print(f"test: n={N}, accuracy if every answer is delivered = {y.mean():.3f}; judge errors (pairs) {audit}")
print("always deliver:", round(rt.operating_point(np.zeros(N), y, 0, **COSTS)["utility"], 3),
      " always escalate:", round(rt.operating_point(np.zeros(N), y, 1, **COSTS)["utility"], 3), "(over capacity)")
for name in s:
    chosen = rt.select_threshold(rt.sweep(s_sel[name], y_sel, **COSTS), N, CAPACITY)
    op = rt.operating_point(s[name], y, chosen["t"], **COSTS)
    by_kind = {}
    for k in mg.MIX:
        m = kind == k
        acc = s[name][m] >= chosen["t"]
        by_kind[k] = {"n": int(m.sum()), "accuracy": round(float(y[m].mean()), 3),
                      "auroc": round(a, 3) if (a := auroc(s[name][m], y[m])) is not None else None,
                      "mean_entropy": round(float(-s[name][m].mean()), 3) if name not in ("likelihood", "p_true") else None,
                      "coverage": round(float(acc.mean()), 3), "false_accept": int((acc & (y[m] == 0)).sum()),
                      "false_reject": int((~acc & (y[m] == 1)).sum())}
    points[name] = {"auroc": round(auroc(s[name], y), 3), "calls": CALLS[name], "selection_utility": round(chosen["utility"], 3),
                    **{k: round(v, 3) if isinstance(v, float) else v for k, v in op.items()}, "over_capacity": op["rejected"] > CAPACITY * N}
    rows.append({"part": "signals", "signal": name, **points[name], "by_kind": by_kind,
                 "frontier": rt.sweep(s[name], y, **COSTS)[::25]})
    print("\n{:<10} AUROC={auroc} calls={calls} t={t} coverage={coverage} risk={risk} utility={utility} rejected={rejected} (right: {rejected_right}) over_capacity={over_capacity}".format(name, **points[name]))
    print("   kind           acc   AUROC  H      cover  false_accept false_reject")
    for k, v in by_kind.items():
        print(f"   {k:<14} {v['accuracy']:.2f}  {v['auroc'] if v['auroc'] is not None else '-':<5}  {v['mean_entropy'] if v['mean_entropy'] is not None else '-':<5}  {v['coverage']:.2f}   {v['false_accept']:<12} {v['false_reject']}")
p_true_brier = brier(s["p_true"], y)
print(f"\nP(True) read as a probability: mean {s['p_true'].mean():.3f}, accuracy {y.mean():.3f}, Brier {p_true_brier:.3f}")

print("\nsample count and sampling temperature, semantic judge")
sweeps = []
for m, temp in ((2, 1.0), (5, 1.0), (10, 1.0), (20, 1.0), (10, 0.5), (10, 1.5)):
    _, ys, _, ss, _ = load(100, m, temp)
    _, yt, kt, st, _ = load(200, m, temp)
    t = rt.select_threshold(rt.sweep(ss["semantic"], ys, **COSTS), N, CAPACITY)["t"]
    op = rt.operating_point(st["semantic"], yt, t, **COSTS)
    mis = kt == "misconception"
    sweeps.append({"m": m, "temperature": temp, "calls": 1 + m, "auroc": round(auroc(st["semantic"], yt), 3),
                   "surface_auroc": round(auroc(st["surface"], yt), 3), "coverage": round(op["coverage"], 3), "risk": round(op["risk"], 3),
                   "utility": round(op["utility"], 3),
                   "misconception_accept_rate": round(float((st["semantic"][mis] >= t).mean()), 3)})
    print("  ", sweeps[-1])
rows += [{"part": "sampling", **r} for r in sweeps]

print("\ncounterexamples: certain (H = 0) and wrong")
bad = [q for q, h in zip(qs, s["semantic"]) if h == 0 and q["label"] == 0]
for q in bad[:4]:
    print("  ", q["kind"], q["samples"][:3])
rows += [{"part": "counterexample", "id": q["id"], "kind": q["kind"], "samples": q["samples"]} for q in bad]

path = labkit.write_run(LAB, "routing", rows, {
    "question": "Does grouping samples by meaning give a better routing signal, and what does it still miss?",
    "workload": {"configuration": f"n={N} per split, m={M}, capacity={CAPACITY}, costs={COSTS}, mix={mg.MIX}", "seeds": [100, 200]},
    "aggregated_metrics": {"operating_points": points, "sampling": sweeps, "judge_errors": audit,
                           "zero_entropy_wrong": len(bad), "p_true_brier": p_true_brier},
    "known_limitations": ["simulation: beliefs, kinds and their mix are chosen in make_generations.py",
                          "one split per seed; no interval is reported here"],
})
print(f"wrote {len(rows)} rows to {path}")
