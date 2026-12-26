"""Lab D experiment 1: exact enumeration on a three-token vocabulary. No sampling.

    python experiments/run_enumeration.py
"""
import pathlib
import sys
from fractions import Fraction as F

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from speculative import enumerate_joint  # noqa: E402

# Position 1 is Lesson 5.5 example A. Position 2 is a fixed synthetic table per first token.
P1, Q1 = [F(5, 10), F(3, 10), F(2, 10)], [F(2, 10), F(2, 10), F(6, 10)]
P2 = [[F(6, 10), F(3, 10), F(1, 10)], [F(1, 10), F(1, 10), F(8, 10)], [F(2, 10), F(5, 10), F(3, 10)]]
Q2 = [[F(3, 10), F(3, 10), F(4, 10)], [F(5, 10), F(4, 10), F(1, 10)], [F(4, 10), F(4, 10), F(2, 10)]]

rows, distance = [], {}
for rule in ("residual", "target"):
    for gamma in (1, 2):
        joint = enumerate_joint(P1, P2, Q1, Q2, gamma, resample=rule)
        for (a, b), got in sorted(joint.items()):
            want = P1[a] * P2[a][b]
            rows.append({"rule": rule, "gamma": gamma, "pair": "abc"[a] + "abc"[b], "emitted": str(got),
                         "target": str(want), "equal": got == want})
        tv = sum(abs(joint[a, b] - P1[a] * P2[a][b]) for a, b in joint) / 2
        distance[f"{rule}, gamma={gamma}"] = float(tv)
        print(f"resample from {rule:8s} gamma={gamma}: total variation from target = {tv} ({float(tv):.4f})")
path = labkit.write_run(LAB, "enumeration", rows, {
    "question": "Does the exact rule reproduce the target joint, and does resampling from p break it?",
    "workload": {"configuration": "three tokens, two positions, exact fractions"},
    "aggregated_metrics": {"total_variation": distance},
    "known_limitations": ["one table pair; the algebra in Lesson 5.5 covers the general case"]})
print(f"wrote {len(rows)} rows to {path}")
