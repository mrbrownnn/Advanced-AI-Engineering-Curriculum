# Module 22 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

All prices, traffic and latencies in these labs are **synthetic**.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Task, attempt, usage and invoice ledger](lab-a-attempt-invoice-ledger/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_ledger.py` |
| [B — Build-versus-API capacity frontier](lab-b-capacity-frontier/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_frontier.py` |
| [C — Cache boundary and quality debt](lab-c-cache-quality-debt/) (BREAK: `starter/bugged_semantic_cache.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_caches.py` |
| [D — Router, cascade, shift and frontier](lab-d-router-cascade-shift/) (reuses Lab C) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_shift.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).
