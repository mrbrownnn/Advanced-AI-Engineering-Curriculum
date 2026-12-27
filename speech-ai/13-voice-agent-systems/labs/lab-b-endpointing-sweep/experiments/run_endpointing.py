"""Lab B experiment 2: fixed, dynamic and learned endpointers on the same held-out turns.

Callers and cue strengths are ASSUMED in traffic.py. The question is what a policy does with
cues of a given strength, not how strong the cues of real speech are.

    python experiments/run_endpointing.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from debounce import VadParams, pauses, segments  # noqa: E402
from endpointing import DynamicDelay, run_endpointer  # noqa: E402
from eot import (align_cues, fit_logistic, matched_fixed_delay, predict,  # noqa: E402
                 threshold_for_share, two_speed_delays)
from traffic import FEATURES, POPULATIONS, make_traffic  # noqa: E402

N, P, FAST, SLOW = 400, VadParams(), 100, 1200
SETS = {"acoustic+prosodic": [0, 1], "all three": [0, 1, 2], "text only": [2]}


def stats(outcomes):
    t = [o.t_eot for o in outcomes if o.t_eot is not None]
    return {"cut": float(np.mean([o.cut for o in outcomes])),
            "alarms_per_turn": float(np.mean([o.false_alarms for o in outcomes])),
            "median": float(np.median(t)), "mean": float(np.mean(t)), "p95": float(np.percentile(t, 95)),
            "no_endpoint": sum(o.t_eot is None for o in outcomes)}


def play(data, delays_of):
    return [run_endpointer(segs, delays_of(turn, segs), turn.end_ms) for turn, segs in data]


def fixed(data, delay):
    return play(data, lambda turn, segs: [delay] * len(segs))


def learned(train, test, columns, share=0.6):
    x = np.array([row for turn, _ in train for row in turn.cues])[:, columns]
    final = np.concatenate([np.arange(len(t.cues)) == len(t.cues) - 1 for t, _ in train])
    w = fit_logistic(x, final.astype(float))
    threshold = threshold_for_share(predict(w, x)[final], share)

    def delays(turn, segs):
        cues = np.array([turn.cues[i] for i in align_cues(segs, turn)])[:, columns]
        return two_speed_delays(predict(w, cues), threshold, FAST, SLOW)
    return play(test, delays)


def dynamic(data):
    out, policy, session = [], None, None
    for turn, segs in data:
        if turn.session != session:
            policy, session = DynamicDelay(300, 3000), turn.session
        delays, gaps = [], pauses(segs)
        for i in range(len(segs)):
            delays.append(policy.delay)
            if i < len(gaps):
                policy.observe(gaps[i])
        out.append(run_endpointer(segs, delays, turn.end_ms))
    return out


def heard(population, seed, scale=1.0):
    turns = make_traffic(population, N, seed, scale)
    return [(t, s) for t in turns if (s := segments(t.windows, P))]


rows, table = [], {}


def report(cell, policy, outcomes):
    s = table.setdefault(cell, {})[policy] = stats(outcomes)
    rows.extend({"cell": cell, "policy": policy, "turn": i, "alarms": o.false_alarms, "t_eot": o.t_eot}
                for i, o in enumerate(outcomes))
    print(f"{cell:26s} {policy:36s} cut {s['cut']:.3f}  alarms/turn {s['alarms_per_turn']:.2f}  "
          f"t_eot median {s['median']:5.0f} mean {s['mean']:5.0f} p95 {s['p95']:5.0f}")


def against_fixed(cell, name, outcomes, data):
    report(cell, name, outcomes)
    t = [o.t_eot for o in outcomes if o.t_eot is not None]
    for statistic in ("median", "mean", "p95"):
        report(cell, f"fixed at equal {statistic}", fixed(data, matched_fixed_delay(t, statistic, P)))


for name, population in POPULATIONS.items():
    train, test = heard(population, 1), heard(population, 2)
    for delay in (300, 500, 800):
        report(name, f"fixed {delay}", fixed(test, delay))
    report(name, "dynamic from 300", dynamic(test))
    for label, columns in SETS.items():
        report(name, f"learned, {label}", learned(train, test, columns))
print("\ncue strength sweep, typical callers, learned from acoustic+prosodic")
for scale in (0.0, 0.5, 1.0, 2.0):
    train, test = (heard(POPULATIONS["typical"], seed, scale) for seed in (1, 2))
    against_fixed(f"cue scale {scale}", "learned", learned(train, test, SETS["acoustic+prosodic"]), test)

path = labkit.write_run(LAB, "endpointing", rows, {
    "question": "Does a learned end-of-turn policy cut fewer turns than a fixed timeout at equal delay?",
    "workload": {"configuration": f"{N} synthetic turns to fit, {N} held out; fast {FAST} ms, slow {SLOW} ms"},
    "aggregated_metrics": table,
    "known_limitations": ["cue strengths are assumed", f"features are abstract scores: {FEATURES}",
                          "the turn goes on after a false alarm; no agent talks over the user"]})
print(f"wrote {len(rows)} rows to {path}")
