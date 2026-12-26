"""Lab A experiment: which test design notices each seeded revision?

Detectors (every one uses your engine and replay):
  one_restart   run the candidate, kill it once during the timer wait, restart it
  restart_sweep run the candidate, kill it at every boundary in turn, restart it
  replay_same   replay retained baseline histories, test environment config unchanged
  replay_moved  the same, with a different clock, random stream and config
Also records the simulated recovery time for every crash point of the baseline.

    python experiments/run_detection.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from engine import run_task, start  # noqa: E402
from replay import NondeterminismError, replay  # noqa: E402
from sim import History, Injector, SimClock, World, run_worker  # noqa: E402
from workflows import REVISIONS, order  # noqa: E402

SEEDS = range(10)


def execute(workflow, seed, *crash_at):
    inj, clock = Injector(*crash_at), SimClock()
    history, world = History("wf-42", clock, inj), World(clock, inj, seed=seed)

    def handler():
        start(history, {})
        run_task(workflow, history, world)

    error = None
    try:
        run_worker(handler, clock, inj)
    except NondeterminismError as exc:
        error = exc
    return history, world, inj, error


def restart_detects(workflow, seed, points=None):
    """(detected, crash points tried). Detected = divergence, or the same key reused
    for a different intent. A restart test has no other reference to compare with."""
    trace = execute(workflow, seed)[2].trace
    chosen = range(len(trace)) if points is None else [trace.index(points)]
    for i in chosen:
        _, world, _, error = execute(workflow, seed, i)
        if error or world.conflicts:
            return True, len(chosen)
    return False, len(chosen)


def replay_detects(workflow, moved):
    for seed in SEEDS:
        history = execute(order, seed)[0]
        env = World(SimClock(10_000 if moved else 0), seed=seed + 1000,
                    config={"region": "us" if moved else "eu"})
        try:
            replay(workflow, history.events, env)
        except NondeterminismError:
            return True
    return False


rows = []
for name, workflow in REVISIONS.items():
    row = {"revision": name}
    for label, point in (("one_restart", "after:TimerStarted"), ("restart_sweep", None)):
        hits = []
        for seed in SEEDS:
            trace_has = point is None or point in execute(workflow, seed)[2].trace
            hits.append(trace_has and restart_detects(workflow, seed, point)[0])
        row[label] = f"{sum(hits)}/{len(hits)} seeds"
    row["replay_same"] = replay_detects(workflow, moved=False)
    row["replay_moved"] = replay_detects(workflow, moved=True)
    rows.append(row)
    print(row)

recovery = []
for i, label in enumerate(execute(order, 1)[2].trace):
    history, *_ = execute(order, 1, i)
    recovery.append({"crash_point": i, "label": label,
                     "completed_at_sim_s": history.events[-1]["t"],
                     "stuck": history.events[-1]["type"] != "Completed"})
times = sorted(r["completed_at_sim_s"] for r in recovery)
summary = {"crash_points": len(recovery), "stuck": sum(r["stuck"] for r in recovery),
           "sim_completion_s_min_median_max": [times[0], times[len(times) // 2], times[-1]]}
print(summary)

path = labkit.write_run(LAB, "detection", rows + recovery, {
    "question": "Which seeded revisions does each test design detect?",
    "workload": {"revisions": len(REVISIONS), "seeds": len(SEEDS)},
    "aggregated_metrics": {"detection": rows, "recovery": summary},
    "known_limitations": [
        "toy runtime; detection depends on these eight hand-written revisions",
        "recovery times are simulated and set by the 30 s queue visibility timeout and the 30 s timer"],
})
print(f"wrote {path}")
