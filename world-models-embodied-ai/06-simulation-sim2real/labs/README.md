# World Models Module 06 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared
plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Throughput and stability sweep](lab-a-throughput-stability/) | CPU | 1.25h | `python -m pytest tests -q`; `python experiments/run_throughput.py`; `run_stability.py`; `run_exploit.py` |
| [B — Randomization width against a pseudo-real simulator](lab-b-randomization-width/) (BREAK: `starter/bugged_actuator.py`) | CPU | 1.75h | `python -m pytest tests -q`; `python experiments/run_delay_audit.py`; `run_transfer.py` |

Run each command from the lab directory. The labs do not depend on each other. They need
`numpy`, `pyyaml`, `pytest` and `hypothesis`; no physics engine and no GPU.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Keep three kinds of numbers apart in every report:

- **exact arithmetic**: stability limits, phase lag, intervals;
- **real wall-clock times** of small NumPy code on your CPU: never a prediction for a GPU simulator;
- **results inside toy simulators**: evidence about a method, never about a robot.
