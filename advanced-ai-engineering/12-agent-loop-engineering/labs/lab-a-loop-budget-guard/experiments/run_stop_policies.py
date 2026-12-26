"""Lab A experiment: stop policies on paired seeded episodes.

Every policy sees the same scripted episodes under the same step cap.
    python experiments/run_stop_policies.py [--seeds 100] [--tolerance 0.05] [--cap 30]
"""
import argparse
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from scipy.stats import binomtest  # noqa: E402

from detector import NoDetector, RepeatCounter, StateDeltaDetector  # noqa: E402
from ledger import BudgetLedger  # noqa: E402
from loop import State, run_episode  # noqa: E402
from simclock import SimClock  # noqa: E402
from tasks import SOLVABLE, STALLED, Recorder, ReplayTask, make_task  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=100)
ap.add_argument("--tolerance", type=float, default=0.05, help="largest acceptable false-stop rate")
ap.add_argument("--cap", type=int, default=30, help="step cap: model calls per episode")
args = ap.parse_args()

LIMITS = {"model_calls": args.cap, "tokens": 10**6, "cost_uusd": 10**6, "tool_attempts": 90, "errors": 30}
DEADLINE_S = 600.0
POLICIES = {"step_cap": NoDetector, "repeat_3": lambda: RepeatCounter(3), "repeat_6": lambda: RepeatCounter(6)}
for w in (2, 4, 8, 12):
    POLICIES[f"delta_w{w}"] = lambda w=w: StateDeltaDetector(w, 2 * w + 4)


def episode(kind, seed, make):
    clock = SimClock()
    rec = Recorder(make_task(kind, seed, clock))
    led = BudgetLedger(LIMITS)
    traj = run_episode(rec, led, make(), clock, deadline_s=DEADLINE_S)
    clock2 = SimClock()
    again = run_episode(ReplayTask(rec, clock2), BudgetLedger(LIMITS), make(), clock2, deadline_s=DEADLINE_S)
    return {"kind": kind, "seed": seed, "success": traj.state is State.SUCCEEDED, "terminal": traj.state.value,
            "reason": traj.reason, "model_calls": led.committed["model_calls"], "tokens": led.committed["tokens"],
            "cost_uusd": led.committed["cost_uusd"], "seconds": clock.now(), "replay_ok": traj.events == again.events}


rows = [{"policy": p, **episode(k, s, make)} for p, make in POLICIES.items()
        for k in SOLVABLE + STALLED for s in range(args.seeds)]
by = {(r["policy"], r["kind"], r["seed"]): r for r in rows}
base = {k[1:]: r for k, r in by.items() if k[0] == "step_cap"}
solved = [k for k, r in base.items() if r["success"]]          # episodes the baseline later solves
stalled = [k for k in base if k[0] in STALLED]

summary = []
print(f"{len(solved)} episodes solved by the baseline, {len(stalled)} genuinely stalled")
print(f"{'policy':10} {'calls saved':>12} {'false stops':>12} {'95% CI':>16} {'verified':>9} {'uUSD/success':>13}")
for p in POLICIES:
    stops = [k for k in solved if not by[(p, *k)]["success"]]
    ci = binomtest(len(stops), len(solved)).proportion_ci(method="exact")
    used, was = (sum(d(k)["model_calls"] for k in stalled) for d in (lambda k: by[(p, *k)], base.get))
    mine = [r for r in rows if r["policy"] == p]
    wins = sum(r["success"] for r in mine)
    s = {"policy": p, "stalled_calls_saved": round(1 - used / was, 4), "false_stop_rate": round(len(stops) / len(solved), 4),
         "false_stop_ci95": [round(float(ci.low), 4), round(float(ci.high), 4)], "verified_success": wins, "offered": len(mine),
         "cost_uusd_per_success": round(sum(r["cost_uusd"] for r in mine) / wins) if wins else None,
         "within_tolerance": bool(ci.high <= args.tolerance), "replay_agreement": all(r["replay_ok"] for r in mine),
         "false_stops_by_kind": {k: sum(1 for x in stops if x[0] == k) for k in SOLVABLE},
         "stalled_mean_calls_by_kind": {k: sum(by[(p, *x)]["model_calls"] for x in stalled if x[0] == k) / args.seeds
                                        for k in STALLED}}
    summary.append(s)
    print(f"{p:10} {s['stalled_calls_saved']:12.1%} {s['false_stop_rate']:12.1%} "
          f"[{ci.low:6.1%}, {ci.high:6.1%}] {wins:9} {s['cost_uusd_per_success'] or '-':>13}")
    print(f"{'':10} false stops by kind {s['false_stops_by_kind']}")

path = labkit.write_run(LAB, "stop-policies", rows, {
    "question": "Does a state-delta detector save calls on stalled episodes within a declared false-stop tolerance?",
    "workload": {"configuration": f"{args.seeds} seeds x {len(SOLVABLE + STALLED)} scripted task kinds",
                 "tolerance": args.tolerance, "limits": LIMITS},
    "aggregated_metrics": {"policies": summary},
    "confidence": {"method": "exact binomial interval on false stops, unit = task seed", "confidence_level": 0.95,
                   "intervals": {s["policy"]: s["false_stop_ci95"] for s in summary}},
    "known_limitations": ["scripted episodes; lengths of flat stretches are assumed distributions",
                          "false-stop rates do not transfer to a real agent"],
})
print(f"wrote {len(rows)} rows to {path}")
