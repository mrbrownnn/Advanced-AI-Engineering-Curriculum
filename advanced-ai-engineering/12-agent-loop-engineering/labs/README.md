# Module 12 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Every lab runs on a
CPU, offline, on a simulated clock. Scripted policies stand in for the model and fake
servers stand in for the tools, so prices, delays and fault rates are assumptions and
not measurements of any real system.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Deterministic loop and budget guard](lab-a-loop-budget-guard/) (BREAK: `starter/bugged_ledger.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_stop_policies.py` |
| [B — Tool contract and observation chaos](lab-b-tool-contract-chaos/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_chaos.py` |
| [C — Recovery, replanning and reflection](lab-c-classified-recovery/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_recovery_matrix.py` |
| [D — Trajectory evaluation under load](lab-d-trajectory-evaluation/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_load.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). The labs do not import each other. Shared
plumbing is in `_shared/`: `labkit.py` (implementation choice, result files) and
`simclock.py` (the clock).
