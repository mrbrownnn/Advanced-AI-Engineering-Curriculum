"""Lesson 17.5 simulations, mix-shift comparison and a rollback drill."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import canary  # noqa: E402
import rollback  # noqa: E402
import sizing  # noqa: E402
import traffic  # noqa: E402
from system import NEW, OLD, FakeSystem  # noqa: E402

R = 400_000


def se(p, n):
    return float((p * (1 - p) / n) ** 0.5)


def emit(rows, row):
    rows.append(row)
    print(row)


def main():
    rows = []
    rng = np.random.default_rng(175)
    for name, nc, nk in [("equal 20 min", 240, 240), ("equal target", 2210, 2210),
                         ("unequal 20 min", 240, 4560), ("unequal target", 1327, 25213)]:
        detect, pass_drop = canary.simulate_rates(nc, nk, 0.93, 0.95, 0.02, R, rng)
        false, pass_null = canary.simulate_rates(nc, nk, 0.95, 0.95, 0.02, R, rng)
        emit(rows, {"kind": "horizon", "design": name, "n_can": nc, "n_ctl": nk,
                    "detection": detect, "false_alarm": false, "ramp_pass_no_drop": pass_null,
                    "false_ramp": pass_drop, "max_mc_se": se(0.5, R)})

    # Canary fraction and graded fraction change duration, not the required counts.
    for fraction in (0.01, 0.05, 0.10, 0.50):
        for graded in (0.05, 0.10):
            rate = sizing.graded_rate(40, fraction, graded)
            n = sizing.n_per_arm(0.95, 0.93)
            rows.append({"kind": "duration", "canary_fraction": fraction, "graded": graded,
                         "hours_equal_arms": sizing.duration_s(n, rate, n, rate) / 3600})
    # Smaller and larger seeded drops at the horizon planned for 2 points.
    for delta in (0.01, 0.02, 0.04):
        detect, _ = canary.simulate_rates(2210, 2210, 0.95 - delta, 0.95, 0.02, R, rng)
        emit(rows, {"kind": "delta", "delta": delta, "detection": detect})

    rng = np.random.default_rng(175)
    for policy, alpha in (("unadjusted", 0.05), ("alpha/10", 0.005)):
        emit(rows, {"kind": "looks", "policy": policy,
                    "detection": canary.simulate_looks(221, 10, 0.93, 0.95, 200_000, rng, alpha),
                    "false_alarm": canary.simulate_looks(221, 10, 0.95, 0.95, 200_000, rng, alpha)})

    rng = np.random.default_rng(1750)
    for sessions in (553, 1050):
        for assignment, icc in (("session", 0.3), ("request", 0.0)):
            out = {"kind": "sessions", "sessions_per_arm": sessions, "assignment": assignment}
            for name, p in (("detection", 0.93), ("false_alarm", 0.95)):
                can = traffic.session_counts(rng, 8000, sessions, 4, p, icc)
                ctl = traffic.session_counts(rng, 8000, sessions, 4, 0.95, icc)
                for unit, fn in (("by_session", canary.session_bounds), ("by_row", canary.row_bounds)):
                    out[f"{name}_{unit}"] = float(canary.stop_fires(fn(can, ctl, 4)[2]).mean())
            emit(rows, out)

    for effect in (0.0, -0.02):
        emit(rows, {"kind": "mix_shift", "true_effect": effect,
                    **canary.compare_log(traffic.shift_log(175, true_effect=effect))})

    system = FakeSystem(17)
    report = rollback.rollback(system, OLD, NEW)
    system.run_to_end()
    emit(rows, {"kind": "rollback", "converted": len(report["converted"]),
                "quarantined": len(report["quarantined"]), "repinned": len(report["repinned"]),
                "unreadable_after": len(system.unreadable()), "clock": system.clock})

    out = labkit.write_run(LAB, "canary", rows, {
        "question": "What do horizon, looks, session blocks and state do to a canary?",
        "workload": {"seeds": [175, 1750, 17], "synthetic": True},
        "known_limitations": ["independent or beta-binomial outcomes; no delay, grader error or drift"],
    })
    print("wrote", out)


if __name__ == "__main__":
    main()
