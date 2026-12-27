"""Lab A experiment 2: measured instability timestep against 2/omega. Deterministic.

    python experiments/run_stability.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from contact import natural_frequency, scene_stable_dt  # noqa: E402
from scene import rest_test  # noqa: E402
from sweep import find_instability_dt  # noqa: E402

GROWTH = 1e4          # energy ratio that counts as unstable
SCENES = {"1 block": (0.1,), "3 equal blocks": (0.1,) * 3, "8 equal blocks": (0.1,) * 8,
          "light under heavy": (0.1, 10.0)}
rows, worst = [], 1.0
for name, masses in SCENES.items():
    for k in (1e4, 2e4):
        for zeta in (0.0, 0.2, 1.0):                # damping ratio of the lightest block on one contact
            w = natural_frequency(k, min(masses))
            c = 2 * zeta * min(masses) * w
            naive = 2 / w
            got = find_instability_dt(lambda dt: rest_test(dt, masses, k, c) > GROWTH, naive / 10, naive * 2)
            rows.append({"scene": name, "k": k, "zeta": zeta, "naive_ms": naive * 1e3, "measured_ms": got * 1e3,
                         "scene_bound_ms": scene_stable_dt(masses, k, c) * 1e3, "naive_over_measured": naive / got})
            worst = max(worst, naive / got)
            print("{scene:18s} k {k:7.0f}  zeta {zeta:.1f}  2/omega {naive_ms:5.2f} ms  measured {measured_ms:5.2f} ms  "
                  "scene bound {scene_bound_ms:5.2f} ms  2/omega is {naive_over_measured:.2f}x too large".format(**rows[-1]))
outside = sum(r["naive_over_measured"] > 2 for r in rows)
print(f"{outside} of {len(rows)} scenes are outside the pre-registered factor of two; worst {worst:.2f}x")
path = labkit.write_run(LAB, "stability", rows, {
    "question": "Is the instability timestep within a factor of two of 2/omega of the stiffest contact?",
    "workload": {"configuration": f"resting stacks, 1e-8 m kick, 4000 steps, unstable = energy ratio > {GROWTH:g}"},
    "aggregated_metrics": {"scenes": len(rows), "outside_factor_two": outside, "worst_ratio": worst},
    "known_limitations": ["1-D linear penalty contact; engines with solvers or implicit damping have other limits"]})
print(f"wrote {len(rows)} rows to {path}")
