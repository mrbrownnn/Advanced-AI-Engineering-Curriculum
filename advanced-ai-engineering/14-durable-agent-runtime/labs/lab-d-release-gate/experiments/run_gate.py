"""Lab D experiment A: compatibility matrix, replay cost growth and fleet recovery.

Replay timings are wall-clock measurements of THIS TOY on this machine.
    python experiments/run_gate.py
"""
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-history-replay")
from corpus import HISTORY_LIMIT, corpus, fulfil_v2, v3_naive  # noqa: E402
from engine import run_task, start  # noqa: E402
from faults import schedule_recovery  # noqa: E402
from gate import check_history, release_decision  # noqa: E402
from replay import replay  # noqa: E402
from revisions import v3_patched  # noqa: E402
from sim import History, World  # noqa: E402

rows = []
histories = corpus()
for name, candidate in (("v3_naive", v3_naive), ("v2_for_all", fulfil_v2), ("v3_patched", v3_patched)):
    checked = [check_history(h, candidate, HISTORY_LIMIT) for h in histories]
    for r in checked:
        rows.append({"part": "matrix", "candidate": name, **r.__dict__})
    for routing in ({}, {1: "old"}, {1: "old", 2: "old"}):
        d = release_decision(checked, routing)
        rows.append({"part": "decision", "candidate": name, "routing": str(routing), "allow": d.allow,
                     "stranded": len(d.stranded), "fraction": round(d.stranded_fraction, 3)})

costs = []
for items in (10, 100, 300):
    history = History()
    start(history, {"version": 2, "items": items})
    run_task(fulfil_v2, history, World())
    events = history.events
    times = []
    for _ in range(5):
        begin = time.perf_counter()
        replay(fulfil_v2, events, World())
        times.append(time.perf_counter() - begin)
    row = {"part": "replay_cost", "items": items, "events": len(events),
           "bytes": len(json.dumps(events)), "toy_replay_ms_median": round(1000 * sorted(times)[2], 3)}
    rows.append(row)
    costs.append(row)

# fleet restart: 190 ordinary runs and 10 large ones, using the measured toy costs
small, large = costs[0]["toy_replay_ms_median"] / 1000, costs[-1]["toy_replay_ms_median"] / 1000
for order, runs in (("large_first", [large] * 10 + [small] * 190), ("large_last", [small] * 190 + [large] * 10)):
    for slots in (1, 4, 16):
        done = schedule_recovery(runs, slots)
        rows.append({"part": "queue", "order": order, "slots": slots,
                     "median_done_ms": round(1000 * sorted(done)[len(done) // 2], 2),
                     "last_done_ms": round(1000 * max(done), 2)})

for row in rows:
    if row["part"] != "matrix":
        print(row)
path = labkit.write_run(LAB, "gate", rows, {
    "question": "Which release candidates and routing plans strand no retained history?",
    "workload": {"histories": len(histories), "history_limit_events": HISTORY_LIMIT},
    "known_limitations": ["toy replay timings, machine dependent", "queue is a calculation, not a load test",
                          "history limit is a toy value"],
    "confidence": {"method": "median of 5 timings", "confidence_level": None, "intervals": {}},
})
print(f"wrote {path}")
