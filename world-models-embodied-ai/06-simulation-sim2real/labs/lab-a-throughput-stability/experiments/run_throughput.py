"""Lab A experiment 1: rho against N, by stage. REAL wall-clock times of this NumPy code on your CPU.

    python experiments/run_throughput.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from scene import Policy, Scene  # noqa: E402
from sweep import STAGES, decimation, knee, rho, time_stages  # noqa: E402

NS, DTS, TC, REPEATS = (1, 8, 64, 512, 4096, 32768), (0.0025, 0.005), 0.02, 5

rows, table = [], {}
for repeat in range(REPEATS):                       # one pass over all cells per repeat, so load drifts hit all
    for dt in DTS:
        for n in NS:
            scene = Scene(n, dt=dt, control_period=TC, seed=repeat)
            stages = time_stages(scene, Policy(6), steps=max(4, min(40, 40000 // n)))
            rows.append({"repeat": repeat, "dt": dt, "n": n, "decimation": decimation(TC, dt), **stages})
for dt in DTS:
    full, physics = [], []
    for n in NS:
        cell = [r for r in rows if r["dt"] == dt and r["n"] == n]
        best = min(cell, key=lambda r: sum(r[s] for s in STAGES))     # least disturbed repeat
        times = sorted(sum(r[s] for s in STAGES) for r in cell)
        full.append(rho(n, TC, times[0]))
        physics.append(rho(n, TC, best["physics"]))
        table[f"dt {dt} / N {n}"] = {"t_b_ms": times[0] * 1e3, "t_b_ms_worst": times[-1] * 1e3,
                                     "rho_full": full[-1], "rho_physics_only": physics[-1],
                                     "share": {s: best[s] / times[0] for s in STAGES}}
        share = "  ".join(f"{s} {best[s] / times[0]:4.0%}" for s in STAGES)
        print(f"dt {dt * 1e3:.1f} ms  N {n:6d}  t_b {times[0] * 1e3:8.3f} ms (worst {times[-1] * 1e3:8.3f})  "
              f"rho {full[-1]:9.0f}  physics only {physics[-1]:9.0f}   {share}")
    table[f"dt {dt} / knee"] = knee(NS, full)
    print(f"dt {dt * 1e3:.1f} ms  knee (log-log slope below 0.5) after N = {knee(NS, full)}")
path = labkit.write_run(LAB, "throughput", rows, {
    "question": "How does rho grow with N, and how much does leaving the policy out inflate it?",
    "workload": {"configuration": f"3-block stack, {REPEATS} repeats, best repeat reported"},
    "aggregated_metrics": table,
    "known_limitations": ["NumPy on one CPU: the knee says nothing about a GPU simulator",
                          "other load on the machine moves the numbers; compare best and worst repeat"]})
print(f"wrote {len(rows)} rows to {path}")
