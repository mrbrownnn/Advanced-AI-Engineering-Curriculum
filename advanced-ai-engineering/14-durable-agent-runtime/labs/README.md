# Module 14 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing:
`_shared/labkit.py` (implementation selection, append-only results) and `_shared/sim.py`
(simulated clock, history, queue, store, crash injection, interleaver).

All four labs are **simulations** in one process. Nothing here measures a real runtime,
database or queue.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — History, replay, crash recovery](lab-a-history-replay/) (BREAK: `starter/bugged_checkpoint.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_detection.py` |
| [B — Effect safety and compensation](lab-b-effect-safety/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_effects.py` |
| [C — Fan-out, fencing, durable HITL](lab-c-fanout-fencing-approval/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_coordination.py` |
| [D — Upgrade and recovery release gate](lab-d-release-gate/) (needs Lab A) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_gate.py`; `python experiments/run_injection.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

Do the labs in order: B's receiver ideas return in D's pipeline, and D imports A's code.
