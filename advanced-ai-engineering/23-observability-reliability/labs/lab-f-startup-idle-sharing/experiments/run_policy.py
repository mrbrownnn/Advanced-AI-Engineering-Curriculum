"""Lab F experiment: phases, then per-gap policy replay across start profiles and gap shapes.

    python experiments/run_policy.py
    LAB_IMPL=solution python experiments/run_policy.py
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import phases  # noqa: E402
from gaps import gap_trace  # noqa: E402
from policy import Policy, Profile, choose, replay  # noqa: E402

PROFILES = json.loads((LAB / "fixtures" / "profiles.json").read_text())
MEAN, INF = 600.0, float("inf")
ZERO_GRID = [Policy("zero", k) for k in (0, 30, 60, 120, 300, 600, 900, 1800, 3600, INF)]
SLEEP_GRID = [Policy("sleep", k) for k in (0, 60, 300, 900)]
WAKE_S, SLEEP_RATE = 5.0, 0.2       # assumed; replace with your own measurement

rows, summary = [], {"phases": {}, "choices": []}
for name, prof in PROFILES.items():
    total, path = phases.critical_path(prof["phases"])
    savings = {p["name"]: round(phases.saving_if_scaled(prof["phases"], p["name"], 0.5), 2) for p in prof["phases"]}
    summary["phases"][name] = {"ready_s": total - 0.6, "first_token_s": total, "path": path,
                               "saving_if_halved": savings, "provenance": prof["provenance"]}
    print(name, round(total, 1), "best phase to halve:", max(savings, key=savings.get))
    for shape in ("exponential", "long_tail", "periodic_jitter"):
        gaps = gap_trace(shape, 20_000, MEAN, seed=0)
        for harm in (0.0, 300.0, 1800.0):
            for gate in (1.0, 0.01):
                p = Profile(start_s=total, wake_s=WAKE_S, sleep_rate=SLEEP_RATE, harm=harm, max_hard_share=gate)
                best = choose(gaps, ZERO_GRID + SLEEP_GRID, p)
                best_zero = choose(gaps, ZERO_GRID, p)
                penalty = min(total, p.timeout_s) + (harm if total > p.slo_s else 0)
                row = {"profile": name, "shape": shape, "harm": harm, "max_hard_share": gate,
                       "P_over_g": penalty / MEAN, "mean_gap": float(gaps.mean()),
                       "median_gap": float(sorted(gaps)[len(gaps) // 2])}
                for tag, b in (("any", best), ("warm_or_zero", best_zero)):
                    row[f"{tag}_policy"] = f"{b[0].after}@{b[0].keep_alive_s}" if b else None
                    if b:
                        row.update({f"{tag}_{k}": b[1][k] for k in ("idle_cost", "cold_penalty", "total_cost",
                                                                    "cold", "timeouts", "hard_share")})
                rows.append(row)
                summary["choices"].append({k: row.get(k) for k in
                                           ("profile", "shape", "harm", "max_hard_share", "P_over_g",
                                            "warm_or_zero_policy", "any_policy")})
                print(f"  {shape:15s} harm={harm:6.0f} gate={gate:4.2f} P/g={penalty / MEAN:5.2f} "
                      f"warm/zero={row['warm_or_zero_policy']} with-sleep={row['any_policy']}")

# What the always-warm and always-zero policies cost on the same trace, for the report.
base = Profile(start_s=44.7, wake_s=WAKE_S, sleep_rate=SLEEP_RATE)
summary["reference_points"] = {f"{p.after}@{p.keep_alive_s}": replay(gap_trace("long_tail"), p, base)
                               for p in (Policy("zero", 0), Policy("zero", INF), Policy("sleep", 0))}

path_ = labkit.write_run(LAB, "policy", rows, {
    "question": "Which idle policy wins, and what flips it: start profile, gap shape or SLO harm?",
    "workload": {"mean_gap_s": MEAN, "gaps": 20_000, "wake_s": WAKE_S, "sleep_rate": SLEEP_RATE},
    "aggregated_metrics": summary,
    "known_limitations": ["phase times are author-reported or synthetic", "replay proves nothing about hardware",
                          "one request ends each gap; no concurrency"],
})
print(f"wrote {path_}")
