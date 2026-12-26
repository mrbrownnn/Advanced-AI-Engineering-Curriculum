"""Lab B, part 1: can any one unlabeled score identify cause or harm?

    python experiments/run_shift_grid.py
"""
import pathlib
import sys

import numpy as np
from scipy.stats import ks_2samp, rankdata

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import signals as Sg  # noqa: E402
from world import FAMILIES, sample  # noqa: E402

BIG, MAGNITUDES, SIZES, SEEDS = 200_000, (0.25, 0.5, 1.0), (300, 3000), range(8)
REF = sample("concept", 0.0, BIG, 7)
EDGES = {b: Sg.quantile_edges(REF["x"], b) for b in (4, 10, 50)}
COUNTS = {b: Sg.bin_counts(REF["x"], e) for b, e in EDGES.items()}
REF_KS, REF_YHAT = REF["x"][:20_000], np.bincount(REF["yhat"], minlength=2)


def scores(cur):
    out = {f"psi_x@{b}": Sg.psi(Sg.bin_counts(cur["x"], EDGES[b]), COUNTS[b], 0.5) for b in EDGES}
    out["ks_x"] = float(ks_2samp(cur["x"], REF_KS).statistic)
    out["mean_x"] = float(abs(cur["x"].mean() - REF["x"].mean()))
    out["psi_yhat"] = Sg.psi(np.bincount(cur["yhat"], minlength=2), REF_YHAT, 0.5)
    return out


def auc(score, positive):
    """Chance that a harmful cell scores above a harmless one. 0.5 = no information."""
    r, k = rankdata(score), positive.sum()
    return float((r[positive].sum() - k * (k + 1) / 2) / (k * (~positive).sum()))


# Harm is a property of the population, so measure it once on a large sample.
truth = {}
cells = [("reference", 0.0)] + [(f, m) for f in FAMILIES for m in MAGNITUDES]
base = Sg.slice_errors(REF)
print(f"{'family':13s} {'m':>4s} {'PSI@10':>7s} {'d_err':>7s} {'d_rare':>7s} harmful")
for f, m in cells:
    cur = sample("concept" if f == "reference" else f, m, BIG, 11)
    e = Sg.slice_errors(cur)
    truth[f, m] = {"psi": scores(cur)["psi_x@10"], "d_err": e["all"][1] - base["all"][1],
                   "d_rare": e["rare"][1] - base["rare"][1], "harmful": Sg.is_harmful(REF, cur)}
    t = truth[f, m]
    print(f"{f:13s} {m:4.2f} {t['psi']:7.3f} {t['d_err']:+7.3f} {t['d_rare']:+7.3f} {t['harmful']}")

rows = []
for n in SIZES:
    for f, m in cells:
        for s in SEEDS:
            cur = sample("concept" if f == "reference" else f, m, n, 1000 + s)
            rows.append({"family": f, "m": m, "n": n, "seed": s, "harmful": truth[f, m]["harmful"], **scores(cur)})

names = ["psi_x@4", "psi_x@10", "psi_x@50", "ks_x", "mean_x", "psi_yhat"]
summary = {}
print("\nPer score: AUC for harm; best accuracy of one threshold (picked on these same rows, so optimistic)")
for n in SIZES:
    sub = [r for r in rows if r["n"] == n]
    y = np.array([r["harmful"] for r in sub])
    majority = float(max(y.mean(), 1 - y.mean()))
    for k in names:
        v = np.array([r[k] for r in sub])
        best = max(float(((v > t) == y).mean()) for t in np.append(v, -1.0))
        summary[f"{k},n={n}"] = {"auc_harm": round(auc(v, y), 3), "best_acc": round(best, 3), "majority": round(majority, 3)}
        print(f"  n={n:5d} {k:9s} AUC={auc(v, y):.3f}  best acc={best:.3f}  (always-majority {majority:.3f})")

# Noise floor: PSI between two samples of the SAME world.
floor = {}
print("\n95th percentile of PSI with no shift at all (200 draws, smoothing 0.5)")
for n in (100, 300, 1000, 10_000):
    v = {b: [] for b in EDGES}
    for s in range(200):
        x = sample("concept", 0.0, n, 50_000 + s)["x"]
        for b in EDGES:
            v[b].append(Sg.psi(Sg.bin_counts(x, EDGES[b]), COUNTS[b], 0.5))
    floor[n] = {b: round(float(np.quantile(v[b], 0.95)), 4) for b in EDGES}
    print(f"  n={n:6d} " + "  ".join(f"{b} bins: {floor[n][b]:.3f}" for b in EDGES))

# Slice prevalence: the same damage inside the slice, seen from the aggregate and from a small labeled canary.
prevalence = {}
print("\nrare_concept at m=0.5, by slice prevalence (last column: slice rows in a canary of 150 labels)")
for share in (0.01, 0.05, 0.20):
    a = Sg.slice_errors(sample("concept", 0.0, BIG, 11, rare=share))
    b = Sg.slice_errors(sample("rare_concept", 0.5, BIG, 11, rare=share))
    prevalence[share] = {"d_all": round(b["all"][1] - a["all"][1], 4), "d_rare": round(b["rare"][1] - a["rare"][1], 4),
                         "canary_rows": 150 * share}
    print(f"  {share:4.2f}  overall {prevalence[share]['d_all']:+.3f}  slice {prevalence[share]['d_rare']:+.3f}  {150 * share:.1f}")

path = labkit.write_run(LAB, "shift-grid", rows, {
    "question": "Does any one unlabeled marginal score identify harm across controlled shift families?",
    "workload": {"configuration": f"{len(cells)} cells x n in {SIZES} x {len(SEEDS)} seeds; harm measured on {BIG} rows"},
    "aggregated_metrics": {"scores": summary, "psi_noise_floor_p95": {str(k): v for k, v in floor.items()},
                           "slice_prevalence": {str(k): v for k, v in prevalence.items()},
                           "population": {f"{f}@{m}": {k: (bool(v) if k == "harmful" else round(v, 4)) for k, v in t.items()}
                                          for (f, m), t in truth.items()}},
    "known_limitations": ["one feature, fixed model, planted families", "AUC and accuracy depend on the mix of families chosen"],
})
print(f"wrote {path}")
