# Module 26 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Memory ledger and recompute boundary](lab-a-memory-ledger/) (BREAK: `starter/bugged_checkpoint.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_boundary.py`; `python experiments/run_measured.py` |
| [B — Parallelism and overlap](lab-b-parallelism-overlap/) (BREAK: `starter/bugged_report.py`) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_configs.py`; `python experiments/run_trace.py`; `python experiments/run_cp_ep.py` |
| [C — Low-precision recipe breaker](lab-c-precision-recipe/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_tensors.py`; `python experiments/run_training.py` |
| [D — Source trace and restart economics](lab-d-restart-economics/) (BREAK: `starter/bugged_store.py`) | CPU + TRACE | 3h + 1.5h | `python -m pytest tests -q`; `python experiments/run_policies.py`; `python experiments/run_drill.py`; answer the questions in `report.md` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). The labs do not import each other. Do A before D:
one trace question refers to Lab A's allocation trace.

Packages: `numpy`, `scipy`, `pytest`, `hypothesis`, `pyyaml`. Lab A also needs CPU `torch`, because
it measures what autograd really saves. All other results come from simulation or software emulation,
and each lab README says which.
