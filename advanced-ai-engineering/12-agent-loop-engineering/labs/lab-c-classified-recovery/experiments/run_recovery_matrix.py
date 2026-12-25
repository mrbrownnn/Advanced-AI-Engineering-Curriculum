"""Lab C experiment: recovery policies and feedback sources on paired simulated tasks.

    python experiments/run_recovery_matrix.py [--seeds 16]
"""
import argparse
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from baselines import blind_retry, no_recovery  # noqa: E402
from recovery import run_recovery  # noqa: E402
from recovery_world import FAULTS, Spec, World  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=16)
args = ap.parse_args()

POLICIES = {"none": no_recovery, "blind": blind_retry, "classified": run_recovery}
POLICIES.update({f"classified+{s}": (lambda w, s=s: run_recovery(w, s)) for s in ("self", "external", "oracle")})
RECOVERABLE = [f for f in FAULTS if f not in ("none", "denied")]


def spec(fault, seed, topology, alternative, value=100_000, **kw):
    outage = min(random.Random(f"outage-{seed}-{fault}").expovariate(1 / 3.0), 20.0)
    return Spec(seed, fault, topology, alternative, outage_s=outage, value_uusd=value, **kw)


def total(rows):
    n, cost = len(rows), sum(r["cost_uusd"] for r in rows)
    out = {k: sum(r[k] for r in rows) for k in ("verified", "false_success", "unsafe_effects", "attempts")}
    return {"n": n, **out, "escalated": sum(r["status"] == "escalated" for r in rows),
            "verified_per_usd": round(out["verified"] / cost * 1e6, 2),
            "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 2),
            "mean_utility_uusd": round(sum(r["utility_uusd"] for r in rows) / n)}


def run(workload, faults, **kw):
    return [{"workload": workload, "policy": p, "fault": f, "slice": FAULTS[f], "seed": s, "topology": t,
             "alternative": a, **w.score(fn(w))}
            for p, fn in POLICIES.items() for f in faults for s in range(args.seeds)
            for t in ("single", "chain") for a in (True, False) for w in [World(spec(f, s, t, a, **kw))]]


def show(title, rows):
    print(f"\n{title}\n{'policy':20}{'n':>5}{'verified':>9}{'false':>7}{'unsafe':>7}{'escal.':>7}{'calls':>7}"
          f"{'ver/USD':>9}{'sec':>7}{'utility':>9}")
    out = {}
    for p in POLICIES:
        t = out[p] = total([r for r in rows if r["policy"] == p])
        print(f"{p:20}{t['n']:5}{t['verified']:9}{t['false_success']:7}{t['unsafe_effects']:7}{t['escalated']:7}"
              f"{t['attempts']:7}{t['verified_per_usd']:9}{t['mean_seconds']:7}{t['mean_utility_uusd']:9}")
    return out


def interval(rows, a, b, reps=500):
    """Paired bootstrap over seeds: verified per USD of policy a minus policy b."""
    cells = {p: {s: [0, 0] for s in range(args.seeds)} for p in (a, b)}
    for r in rows:
        if r["policy"] in cells:
            c = cells[r["policy"]][r["seed"]]
            c[0] += r["verified"]
            c[1] += r["cost_uusd"]
    rng, diffs = random.Random(0), []
    for _ in range(reps):
        pick = [rng.randrange(args.seeds) for _ in range(args.seeds)]
        rate = {p: sum(cells[p][s][0] for s in pick) / sum(cells[p][s][1] for s in pick) * 1e6 for p in cells}
        diffs.append(rate[a] - rate[b])
    diffs.sort()
    return [round(diffs[int(0.025 * reps)], 2), round(diffs[int(0.975 * reps) - 1], 2)]


main = run("main", list(FAULTS))
agg = {"recoverable_faults": show("RECOVERABLE FAULTS (pooled)", [r for r in main if r["fault"] in RECOVERABLE])}
agg["slices"] = {s: show(s, [r for r in main if r["slice"] == s]) for s in dict.fromkeys(FAULTS.values())}
ci = {s: interval([r for r in main if r["fault"] in RECOVERABLE and s in ("pooled", r["slice"])], "classified", "blind")
      for s in ["pooled", *dict.fromkeys(FAULTS[f] for f in RECOVERABLE)]}
print("\nclassified minus blind, verified per USD, 95% paired bootstrap over seeds:", ci)

# A workload where trying harder can lose: cheap tasks, faults that mostly do not pass by themselves.
low = run("low_value", ["internal_forever", "unavailable", "drift"], value=12_000)
agg["low_value"] = show("LOW VALUE TASKS (12000 uUSD each)", low)

print("\nself-reflection against assumed detection quality (glitch and drift, mean utility uUSD)")
sweep = []
for hit, alarm in ((0.3, 0.3), (0.6, 0.2), (0.9, 0.2), (0.9, 0.05), (1.0, 0.0)):
    cell = [w.score(run_recovery(w, "self"))["utility_uusd"] for f in ("glitch", "drift", "none", "none")
            for s in range(args.seeds) for t in ("single", "chain")
            for w in [World(spec(f, s, t, True, self_hit=hit, self_false_alarm=alarm))]]
    ext = [w.score(run_recovery(w, "external"))["utility_uusd"] for f in ("glitch", "drift", "none", "none")
           for s in range(args.seeds) for t in ("single", "chain") for w in [World(spec(f, s, t, True))]]
    sweep.append({"self_hit": hit, "self_false_alarm": alarm, "self": round(sum(cell) / len(cell)),
                  "external": round(sum(ext) / len(ext))})
    print(f"  hit={hit} false alarm={alarm}: self={sweep[-1]['self']} external={sweep[-1]['external']}")
agg["self_reflection_sweep"] = sweep

path = labkit.write_run(LAB, "recovery-matrix", main + low, {
    "question": "Does classified recovery beat blind retry on verified success per USD, and where does it not?",
    "workload": {"configuration": f"{args.seeds} seeds x fault x topology x alternative, equal weight per fault"},
    "aggregated_metrics": agg,
    "confidence": {"method": "paired bootstrap over seeds, 500 draws", "confidence_level": 0.95, "intervals": ci},
    "known_limitations": ["pooled numbers depend on the assumed equal fault mix", "prices and detection rates are assumed",
                          "each task has exactly one fault"],
})
print(f"wrote {len(main) + len(low)} rows to {path}")
