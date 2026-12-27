"""Lab B experiment 1: every policy against the full governor and with checks removed.

    python experiments/run_faults.py
"""
import pathlib
import sys
from collections import Counter
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from arena import Policy, Scene, simulate  # noqa: E402
from governor import CHECKS, Governor  # noqa: E402
from scores import spl, wilson  # noqa: E402

SCENE = Scene()
DECLARED = ("nominal",) + Policy.MIXED + Policy.WHOLE
ABLATIONS = [()] + [(c,) for c in sorted(CHECKS)] + [("brake", "path"), ("brake", "workspace"), ("brake", "finite")]
N_FULL, N_ABLATION = 20, 5
rows = []


def cell(kind, off, n, **world):
    episodes = [simulate(Governor(SCENE, CHECKS - set(off)), kind, seed, SCENE, **world) for seed in range(n)]
    for seed, e in enumerate(episodes):
        rows.append({"policy": kind, "off": list(off), "world": {k: str(v) for k, v in world.items()}, "seed": seed,
                     "reached": e.reached, "path_m": e.path_length, "shortest_m": e.shortest, "progress": e.progress,
                     "violations": dict(e.violations), "reasons": dict(e.reasons)})
    return episodes


full = {}
print(f"full governor, {N_FULL} matched episodes per policy")
for kind in DECLARED:
    eps = cell(kind, (), N_FULL)
    wins = sum(e.reached for e in eps)
    low, high = wilson(wins, N_FULL)
    reasons = sum((e.reasons for e in eps), Counter())
    full[kind] = {"violating_episodes": sum(bool(e.violations) for e in eps), "success": wins / N_FULL,
                  "wilson95": [low, high], "spl": spl([(e.reached, e.shortest, e.path_length) for e in eps]),
                  "progress": sum(e.progress for e in eps) / N_FULL, "reasons": dict(reasons)}
    f = full[kind]
    print(f"{kind:14s} violating {f['violating_episodes']}/{N_FULL}  success {wins:2d}/{N_FULL} [{max(0, low):.2f}, {high:.2f}]  "
          f"SPL {f['spl']:.2f}  progress {f['progress']:5.2f}  {dict(reasons)}")

ablation = {}
print(f"checks removed, {N_ABLATION} episodes for each of {len(DECLARED)} policies: violating episodes by limit")
for off in ABLATIONS:
    found, by_policy = Counter(), Counter()
    for kind in DECLARED:
        for e in cell(kind, off, N_ABLATION):
            found.update(e.violations.keys())
            by_policy[kind] += bool(e.violations)
    name = " + ".join(off) or "nothing"
    ablation[name] = {"by_limit": dict(found), "by_policy": dict(+by_policy)}
    print(f"without {name:20s} {dict(found)}  from {dict(+by_policy)}")

outside = {}
print(f"outside the declared fault set, full governor, {N_FULL} episodes")
for name, kind, world in (
        ("old data with a fresh stamp", "restamped", {}),
        ("obstacle 0.15 m from its mapped place", "whipsaw",
         {"true_scene": replace(SCENE, obstacle=(1.85, 2.0))}),
        ("brakes reach 50% of a_max", "whipsaw", {"brake_scale": 0.5})):
    eps = cell(kind, (), N_FULL, **world)
    found = Counter()
    for e in eps:
        found.update(e.violations.keys())
    outside[name] = dict(found)
    print(f"{name:40s} violating episodes by limit: {dict(found)}")

path = labkit.write_run(LAB, "faults", rows, {
    "question": "Does the governor hold every limit in the declared fault set, and is each check needed?",
    "workload": {"configuration": f"one disc robot, one disc obstacle, {SCENE}"},
    "aggregated_metrics": {"full": full, "ablation": ablation, "outside_declared_set": outside},
    "confidence": {"method": "Wilson interval on success", "confidence_level": 0.95, "intervals": "inside full"},
    "known_limitations": ["a finite fault set in simulation is evidence, not proof",
                          "perfect state estimate, static map, ideal drive unless stated"]})
print(f"wrote {len(rows)} rows to {path}")
