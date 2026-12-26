"""Lab D experiment 2: a restore drill. Real training steps on a tiny state, real files, injected faults.

    python experiments/run_drill.py
"""
import pathlib
import sys
import tempfile

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_store import save  # noqa: E402
from disk import Disk, Killed  # noqa: E402
from restore import newest_restorable  # noqa: E402

DATA = np.random.default_rng(0).normal(size=(256, 8))
TARGET = DATA @ np.arange(8.0)


def advance(state, steps):
    """Gradient descent with momentum. The data order depends only on the step number."""
    s = {k: v.copy() for k, v in state.items()}
    for _ in range(steps):
        i = int(s["step"][0]) * 16 % 256
        x, y = DATA[i:i + 16], TARGET[i:i + 16]
        s["moment"] = 0.9 * s["moment"] + x.T @ (x @ s["weights"] - y) / 16
        s["weights"] = s["weights"] - 0.02 * s["moment"]
        s["step"] = s["step"] + 1
    return s


START = {"weights": np.zeros(8), "moment": np.zeros(8), "step": np.zeros(1)}
WANT = advance(START, 60)       # the run that never fails
rows = []
for fault, setting in (("none", {}), ("killed after staging, before upload", None), ("killed in the 2nd write", {"kill_at": 1}),
                       ("killed in the manifest", {"kill_at": 3}), ("one byte flipped in the weights", {"flip_at": 0})):
    with tempfile.TemporaryDirectory() as root:
        disk, state = Disk(root), START
        for step in (10, 20, 30):
            state = advance(state, 10)
            if step == 30:
                if setting is None:
                    break               # the snapshot exists only in this process
                for k, v in setting.items():
                    setattr(disk, k, v)
            try:
                save(disk, step, state)
            except Killed:
                break
        folders = sorted({n.split("/")[0] for n in disk.names()})
        found = newest_restorable(Disk(root))
        step, restored = found if found else (0, START)
        end = advance(restored, 60 - step)
        row = {"fault": fault, "newest_folder": folders[-1], "restored_step": step, "steps_lost": 30 - step,
               "same_as_uninterrupted_run": all(np.array_equal(end[k], WANT[k]) for k in WANT)}
    rows.append(row)
    print(row)
path = labkit.write_run(LAB, "drill", rows, {
    "question": "After each fault, which checkpoint is restored, and does the run end in the same state?",
    "workload": {"configuration": "8 weights, 60 steps, a checkpoint every 10 steps, faults in the third one"},
    "aggregated_metrics": {r["fault"]: r for r in rows},
    "known_limitations": ["one process, small local files", "faults are injected by disk.py"]})
print(f"wrote {len(rows)} rows to {path}")
