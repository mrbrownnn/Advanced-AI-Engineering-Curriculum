# World Models Module 04 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared
plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Action tokenizer and contract audit](lab-a-action-tokenizer-audit/) (BREAK: `starter/bugged_adapter.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_audit.py` |
| [B — Control-loop latency budget](lab-b-control-loop-budget/) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_budget.py`; `python experiments/run_stand_in.py` |

Run each command from the lab directory. The labs do not depend on each other. Lab B needs CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Keep three kinds of numbers apart in every report:

- **synthetic data**: Lab A errors follow from assumed motions;
- **simulated times**: `run_budget.py` uses the illustrative times of Lesson WM4.4;
- **real measurements of a tiny untrained model on your CPU**: `run_stand_in.py`. They say nothing
  about the speed of a real VLA.
