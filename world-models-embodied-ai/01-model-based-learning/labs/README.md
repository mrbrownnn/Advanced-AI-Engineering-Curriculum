# World Models Module 01 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared
plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Dyna-Q versus Q-learning at a matched real-step budget](lab-a-dyna-real-steps/) (BREAK: `starter/bugged_agent.py`) | CPU | 1.25h | `python -m pytest tests -q`; `python experiments/run_real_steps.py`; `python experiments/run_wall_move.py` |
| [B — Compounding error and model exploitation](lab-b-model-exploitation/) (needs CPU `torch`) | CPU | 1.75h | `python -m pytest tests -q`; `python experiments/run_horizon.py`; `python experiments/run_planner.py`; `python experiments/run_coverage.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Both labs use small environments that are written out in `starter/`, so no RL library is
needed. In these labs a "real" step is one step of that small environment. The results are
about these toys. They show a mechanism and a way to measure it, not the size of the effect on a robot.
