# World Models Module 03 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared
plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Open-loop vs MPC under a biased model](lab-a-openloop-vs-mpc/) (BREAK: `starter/bugged_service.py`) | CPU | 1.75h | `python -m pytest tests -q`; `python experiments/run_bias_and_push.py`; `python experiments/run_horizon_and_deadline.py` |
| [B — Exploitation sweep and distillation](lab-b-exploitation-and-distillation/) | CPU | 1.25h | `python -m pytest tests -q`; `python experiments/run_exploitation.py`; `python experiments/run_distillation.py` |

Run each command from the lab directory. The labs need only NumPy and do not depend on
each other. Do A first: it teaches the replanning loop that B takes for granted.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

All plants are toys written for these labs. Returns are results about the toys. Latency
labelled "measured" is NumPy on your CPU; latency labelled "assumed" is arithmetic.
