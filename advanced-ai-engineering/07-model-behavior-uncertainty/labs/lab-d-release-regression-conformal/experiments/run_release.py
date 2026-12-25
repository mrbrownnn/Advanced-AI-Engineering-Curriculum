"""Lab D experiment 2: is the new release worse, or did the judge change?

    python experiments/run_release.py

Slices and margins are declared below, before any score is read. ECE comes from
your Lab B metrics.py.
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402
import make_releases as mr  # noqa: E402

labkit.use_impl(LAB, "lab-b-calibration-under-shift")
import regression as rg  # noqa: E402
from metrics import brier, ece  # noqa: E402

N, MARGIN, SEED = 3000, 0.05, 17
MARGINS = {"overall": 0.02, **dict.fromkeys(mr.SHARE, MARGIN)}


def col(items, release, field):
    return [it[release][field] for it in items]


def groups(items):
    return {"overall": items, **{s: [it for it in items if it["slice"] == s] for s in mr.SHARE}}


def analyse(items):
    """Paired deltas on adjudicated labels, judge crossing and diagnosis, per slice."""
    out = {}
    for name, g in groups(items).items():
        cross = rg.judge_cross({(r, j): col(g, r, f"judge_{j}") for r in ("old", "new") for j in ("old", "new")})
        gold = rg.paired_delta(col(g, "old", "gold"), col(g, "new", "gold"))
        out[name] = {"gold": gold, "cross": cross, "diagnosis": rg.diagnose(cross, gold["delta"], MARGINS[name])}
    return out


rows = []
runs = {"planted": mr.make(N, SEED), "nothing changed": mr.make(N, SEED, {}),
        "nothing changed + outage": mr.make(N, SEED, {}, new_outage=True)}
summary = {}
for label, items in runs.items():
    res = analyse(items)
    gate = rg.release_gate({k: v["gold"] for k, v in res.items()}, MARGINS)
    print(f"\n{label}: n={N}")
    print("  slice       n     dashboard  old judge  new judge  adjudicated [95% interval]   diagnosis  gate")
    for name, v in res.items():
        c, g = v["cross"], v["gold"]
        print("  {:<10} {:>5}  {:+.3f}     {:+.3f}     {:+.3f}     {:+.3f} [{:+.3f}, {:+.3f}]      {:<9}  {}".format(
            name, g["n"], c["naive"], c["release_effect"]["old"], c["release_effect"]["new"], g["delta"], *g["ci"], v["diagnosis"], gate[name]))
        rows.append({"part": "slices", "run": label, "slice": name, **g, "ci": list(g["ci"]), "dashboard_delta": c["naive"],
                     "release_effect": c["release_effect"], "judge_effect": c["judge_effect"], "diagnosis": v["diagnosis"], "gate": gate[name]})
    cal = {}
    for rel in ("old", "new"):
        q = col(items, rel, "confidence")
        cal[rel] = {"ece5_dashboard": round(ece(q, col(items, rel, f"judge_{rel}")), 4), "ece5_adjudicated": round(ece(q, col(items, rel, "gold")), 4),
                    "brier_adjudicated": round(brier(q, col(items, rel, "gold")), 4)}
        g = [it for it in items if it["slice"] == "vi/dated"]
        cal[rel]["ece5_vi_dated"] = round(ece(col(g, rel, "confidence"), col(g, rel, "gold")), 4)
        cal[rel]["high_severity_wrong"] = sum(it["severity"] == "high" and not it[rel]["gold"] for it in items)
    print("  calibration", cal)
    summary[label] = {"gate": gate, "calibration": cal}

print("\nhow often each verdict appears over 200 repeated anchor suites, slice vi/dated")
power = []
for world, effect in (("planted", None), ("nothing changed", {})):
    for n in (300, 1000, 3000):
        count = {"block": 0, "pass": 0, "inconclusive": 0}
        for s in range(200):
            g = [it for it in mr.make(n, 10_000 + s, effect) if it["slice"] == "vi/dated"]
            d = {"vi/dated": rg.paired_delta(col(g, "old", "gold"), col(g, "new", "gold"))} if g else {}
            count[rg.release_gate(d, {"vi/dated": MARGIN})["vi/dated"]] += 1
        power.append({"part": "power", "world": world, "suite_size": n, "slice_items": round(n * mr.SHARE["vi/dated"]), **{k: v / 200 for k, v in count.items()}})
        print("  ", {k: v for k, v in power[-1].items() if k != "part"})
rows += power

path = labkit.write_run(LAB, "release", rows, {
    "question": "Which release differences survive a fixed judge and a slice view?",
    "workload": {"configuration": f"{N} matched anchor items, margins {MARGINS}", "seed": SEED},
    "aggregated_metrics": {"runs": summary, "power": power},
    "confidence": {"method": "paired normal interval per slice, no multiplicity correction", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["simulation: the regression and the judge error rates are planted in make_releases.py"],
})
print(f"wrote {len(rows)} rows to {path}")
