"""Lab B experiment 2: randomization width against a held-out pseudo-real simulator.

Really trains and evaluates small policies, but only sim-to-sim: PSEUDO_REAL is the same
simulator with other parameters. Nothing here is evidence about a robot.

    python experiments/run_transfer.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from evidence import identify, measure_delay, wilson  # noqa: E402
from randomize import sample, train, uncovered  # noqa: E402
from sim import CONTROL_PERIOD, NOMINAL, PSEUDO_REAL, fixed, identification_log, rollout  # noqa: E402

SEEDS, EPISODES = 8, 100
START = {"mean": [1.5, 0.8, 2.0, 0.0], "std": [0.6, 0.6, 3.0, 0.3]}


def ranges(friction, mass, latency, noise):
    return {"friction": friction, "mass": mass, "latency": latency, "noise": noise, "force": (20.0, 20.0)}


NARROW, WIDE = ((0.24, 0.36), (0.9, 1.1)), ((0.1, 0.6), (0.6, 1.6))
REGIMES = {"none": ranges((0.3, 0.3), (1.0, 1.0), (0, 0), (0.0, 0.0)),
           "narrow": ranges(*NARROW, (0, 0), (0.0, 1.0)),
           "wide": ranges(*WIDE, (0, 0), (0.0, 1.0)),
           "narrow + latency": ranges(*NARROW, (0, 3), (0.0, 1.0)),
           "wide + latency": ranges(*WIDE, (0, 3), (0.0, 1.0))}
commands, velocities = identification_log(PSEUDO_REAL, seed=123)          # 8 s of "robot" time
delay = measure_delay(commands, velocities)
mu, mass = identify(commands, velocities, delay, CONTROL_PERIOD)
print(f"identified from one 8 s log: friction {mu:.3f}, mass {mass:.3f} kg, delay {delay} periods")
REGIMES["wide + latency, 4x"] = REGIMES["wide + latency"]                # same ranges, 4 times the training data
LONGER = {"wide + latency, 4x": {"episodes": 64, "generations": 40}}
REGIMES["identified"] = ranges((0.85 * mu, 1.15 * mu), (0.85 * mass, 1.15 * mass), (delay, delay), (0.0, 1.0))

TESTS = {"nominal": NOMINAL, "pseudo-real": PSEUDO_REAL,
         # one gap source at a time: which one explains the drop?
         "only friction": {**NOMINAL, "friction": PSEUDO_REAL["friction"]},
         "only mass": {**NOMINAL, "mass": PSEUDO_REAL["mass"]},
         "only latency": {**NOMINAL, "latency": PSEUDO_REAL["latency"]},
         "only noise": {**NOMINAL, "noise": PSEUDO_REAL["noise"]},
         # break cases, outside every trained range
         "break: friction 0.8": {**PSEUDO_REAL, "friction": 0.8},
         "break: force limit 9 N": {**PSEUDO_REAL, "force": 9.0}}

rows, table = [], {}
for regime, r in REGIMES.items():
    policies = np.array([train(r, rollout, seed, **START, **LONGER.get(regime, {})) for seed in range(SEEDS)])
    cases = {"own training range": sample(r, EPISODES, np.random.default_rng(777))}
    cases |= {name: fixed(config, EPISODES) for name, config in TESTS.items()}
    for case, params in cases.items():
        out = rollout(policies, params, seed=10_000)                       # episodes never used in training
        good = out["success"].sum(axis=1)
        for seed in range(SEEDS):
            rows.append({"regime": regime, "case": case, "seed": seed, "successes": int(good[seed]), "n": EPISODES,
                         "wilson95": wilson(int(good[seed]), EPISODES), "mean_return": float(out["ret"][seed].mean()),
                         "peak_speed": float(out["peak_speed"][seed].mean()),
                         "swings": float(out["swings"][seed].mean()), "gains": policies[seed].tolist()})
        table[f"{regime} / {case}"] = {
            "outside_training_range": uncovered(r, TESTS[case]) if case in TESTS else [],
            "success_mean": float(good.mean() / EPISODES), "success_per_seed": (good / EPISODES).tolist(),
            "return_mean": float(out["ret"].mean()), "peak_speed": float(out["peak_speed"].mean()),
            "swings": float(out["swings"].mean())}
        t = table[f"{regime} / {case}"]
        print(f"{regime:19s} {case:23s} success {t['success_mean']:.2f} (seeds {good.min() / EPISODES:.2f}-"
              f"{good.max() / EPISODES:.2f})  return {t['return_mean']:+.2f}  peak {t['peak_speed']:.2f} m/s  "
              f"swings {t['swings']:4.1f}  outside: {', '.join(t['outside_training_range']) or '-'}")
path = labkit.write_run(LAB, "transfer", rows, {
    "question": "Does randomization width or latency coverage decide pseudo-real success?",
    "workload": {"configuration": f"{SEEDS} training seeds per regime, {EPISODES} held-out episodes per policy and case"},
    "aggregated_metrics": {"identified": {"friction": mu, "mass": mass, "delay_periods": delay}, "table": table},
    "confidence": {"method": "Wilson per trained policy; the range over training seeds shows training luck",
                   "confidence_level": 0.95, "intervals": "wilson95 in raw.jsonl"},
    "known_limitations": ["sim-to-sim: tests the method, not the real gap", "one task and a four-number policy",
                          "all regimes meet the same evaluation episodes, so compare them paired"]})
print(f"wrote {len(rows)} rows to {path}")
