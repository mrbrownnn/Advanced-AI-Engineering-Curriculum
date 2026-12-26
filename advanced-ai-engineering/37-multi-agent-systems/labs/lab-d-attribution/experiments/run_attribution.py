"""Lab D: accuracy and cost of four attribution methods on seeded errors. SIMULATION.

    python experiments/run_attribution.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from attribution import all_at_once, binary_search, evaluate, log_rows, replay, step_by_step  # noqa: E402
from env import Env, Judge, make_trajectory  # noqa: E402

N = 200
BASE = dict(length=20, agents=4, position=None, symptom=False, noise=0.4, persistence=0.2, flake=0.02)
SWEEPS = {"length": (8, 20, 60), "agents": (2, 4, 8), "position": (0.1, 0.5, 0.9),
          "symptom": (False, True), "noise": (0.1, 0.4, 0.8), "persistence": (0.0, 0.2, 0.6, 0.9),
          "flake": (0.0, 0.02, 0.2)}


def run(cfg: dict) -> dict:
    trajectories = [make_trajectory(i, cfg["length"], cfg["agents"], later_symptom=cfg["symptom"],
                                    position=cfg["position"]) for i in range(N)]
    judge = Judge(noise=cfg["noise"])
    out = {}
    for name, method in (("all_at_once", all_at_once), ("step_by_step", step_by_step),
                         ("binary_search", binary_search), ("replay", replay)):
        env = Env(persistence=cfg["persistence"], flake=cfg["flake"])
        blames = [method(t, env if method is replay else judge) for t in trajectories]
        out[name] = evaluate(trajectories, blames, env)
    return out


def main():
    rows = []
    for variable, values in SWEEPS.items():
        for value in values:
            cfg = {**BASE, variable: value}
            print(f"\n{variable}={value}\n  method         step [95%]           agent  fix    symptom calls  inconcl")
            for method, r in run(cfg).items():
                rows.append({"varied": variable, "method": method, **cfg, **r})
                print(f"  {method:14s} {r['step_accuracy']:.2f} [{r['step_ci'][0]:.2f}, "
                      f"{r['step_ci'][1]:.2f}]   {r['agent_accuracy']:.2f}   {r['fix_success']:.2f}   "
                      f"{r['symptom_blamed']:.2f}    {r['calls']:5.1f}  {r['inconclusive']:.2f}")
    log = log_rows(make_trajectory(0))
    rows.append({"example_log": log})
    path = labkit.write_run(LAB, "attribution", rows, {
        "question": "How accurate is each attribution method on seeded errors, and at what cost?",
        "workload": {"trajectories_per_cell": N, "base": BASE},
        "confidence": {"method": "Wilson interval over trajectories", "confidence_level": 0.95,
                       "intervals": {}},
        "known_limitations": ["scripted judge and scripted re-execution",
                              "one decisive error per trajectory"]})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
