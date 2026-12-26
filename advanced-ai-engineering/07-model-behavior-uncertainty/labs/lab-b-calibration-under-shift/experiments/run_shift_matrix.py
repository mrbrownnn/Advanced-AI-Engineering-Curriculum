"""Lab B experiment: fit T once in-distribution, freeze it, test it under five shifts.

    python experiments/run_shift_matrix.py

Intervals resample users. "gain" is raw minus scaled, so a positive gain means
temperature scaling helped.
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402
import make_logits  # noqa: E402

labkit.use_impl(LAB)
import metrics as mt  # noqa: E402
import temperature as tp  # noqa: E402

SEED, EPS = 7, 1e-3
GAIN, HARM, FALLBACK = 1.0, 4.0, 0.3        # Lesson 7.3 exercise costs


def utility(q, y):
    """Mean utility per item if the system trusts q: deliver when its own expected value wins."""
    accept = q * GAIN - (1 - q) * HARM > -FALLBACK
    return float(np.where(accept, np.where(y == 1, GAIN, -HARM), -FALLBACK).mean()), float(accept.mean())


def risk_at(q, y, coverage):
    """Error rate among the most confident `coverage` share of items."""
    top = np.argsort(-q, kind="stable")[:int(len(q) * coverage)]
    return float(1 - y[top].mean())


# Lineage: one pool of users is cut into calibration and in-distribution test. The
# toy model is fixed, so the "fit" split of the spec (used to train a learned
# confidence) stays unused here; it is reserved for your optional extension.
pool = make_logits.make(3000, "in_dist", SEED)
parts = tp.split_by_unit(pool["unit"], {"fit": 0.2, "cal": 0.3, "test": 0.5}, SEED)
cal = parts["cal"]
T = tp.fit_temperature(pool["z"][cal], pool["label"][cal])
pred, _ = tp.answer_confidence(pool["z"][cal])
base_rate = float((pred == pool["label"][cal]).mean())
print(f"T fitted on {len(cal)} calibration items: {T:.3f}; calibration accuracy {base_rate:.3f}")

rows, shifts, groups = [], [], []
for shift in make_logits.SHIFTS:
    d, idx = (pool, parts["test"]) if shift == "in_dist" else (make_logits.make(1500, shift, SEED), None)
    idx = np.arange(len(d["unit"])) if idx is None else idx
    z, lang, unit = d["z"][idx], d["lang"][idx], d["unit"][idx]
    pred, raw = tp.answer_confidence(z)
    y = (pred == d["label"][idx]).astype(int)
    toks = [d["tokens"][i] for i in idx]
    signals = {"raw": raw, "scaled": tp.answer_confidence(z, T)[1], "self_report": d["self_report"][idx],
               "seq_sum": np.exp([tp.sequence_logprob(t, False) for t in toks]),
               "seq_mean": np.exp([tp.sequence_logprob(t, True) for t in toks]),
               "constant": np.full(len(y), base_rate)}
    print(f"\n{shift}: n={len(y)} accuracy={y.mean():.3f}")
    for name, q in signals.items():
        value, inf_items = mt.nll(q, y)
        u, cov = utility(q, y)
        r = {"shift": shift, "signal": name, "n": len(y), "accuracy": float(y.mean()), "brier": mt.brier(q, y),
             "nll": value if np.isfinite(value) else "inf", "nll_infinite_items": len(inf_items),
             "nll_clipped": mt.nll(q, y, EPS)[0], "ece5": mt.ece(q, y), "auroc": mt.auroc(q, y),
             "risk_at_50": risk_at(q, y, 0.5), "utility": u, "accepted": cov, "bins": mt.reliability_table(q, y)}
        rows.append(r)
        print("  {:<11} brier={:.4f} nll_clip={:.3f} inf_items={:<4} ece5={:.3f} auroc={:.3f} risk@50={:.3f} utility={:+.3f} accept={:.2f}".format(
            name, r["brier"], r["nll_clipped"], len(inf_items), r["ece5"], r["auroc"], r["risk_at_50"], u, cov))
    s = signals["scaled"]
    out = {"shift": shift}
    for metric, f in (("brier", mt.brier), ("nll", lambda q, y: mt.nll(q, y, EPS)[0]), ("ece5", mt.ece)):
        out[f"{metric}_gain"] = round(f(raw, y) - f(s, y), 4)
        ci = mt.unit_bootstrap_ci(unit, lambda i: f(raw[i], y[i]) - f(s[i], y[i]), seed=SEED)
        out[f"{metric}_ci95"] = [round(v, 4) for v in ci]
    shifts.append(out)
    print("  gain from scaling:", {k: v for k, v in out.items() if k != "shift"})
    for g in ("en", "xx"):
        m = lang == g
        groups.append({"shift": shift, "lang": g, "n": int(m.sum()), "accuracy": round(float(y[m].mean()), 3),
                       "mean_q_minus_accuracy": round(float(s[m].mean() - y[m].mean()), 4), "ece5": round(mt.ece(s[m], y[m]), 4)})
        print("  scaled, subgroup", groups[-1])

path = labkit.write_run(LAB, "shift-matrix", rows, {
    "question": "Does a temperature fitted in-distribution keep its proper-score gain under each shift?",
    "workload": {"configuration": "toy 4-way QA model, make_logits.py", "seed": SEED, "fitted_T": T,
                 "ece_edges": list(mt.FIVE_BINS), "nll_clip_eps": EPS},
    "aggregated_metrics": {"scaling_gain": shifts, "subgroups_scaled": groups},
    "confidence": {"method": "percentile bootstrap over users, 200 resamples, T held fixed", "confidence_level": 0.95,
                   "intervals": {s["shift"]: s["nll_ci95"] for s in shifts}},
    "known_limitations": ["simulation: shift sizes and directions are chosen in make_logits.py",
                          "intervals do not include the uncertainty of the fitted T"],
})
print(f"wrote {len(rows)} rows to {path}")
