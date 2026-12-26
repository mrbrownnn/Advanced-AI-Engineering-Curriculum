# Module 20 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Placement plan, router, and failure domains](lab-a-placement-router-faults/) (simulated) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_routing.py`; `python experiments/run_faults.py` |
| [B — Collective cost and tensor parallelism](lab-b-collective-tensor-parallel/) (measured on local CPU processes) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_measured.py`; `python experiments/run_link_grid.py` |
| [C — Forward-only pipeline, expert skew, and context blocks](lab-c-pipeline-experts-context/) (simulated) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_pipeline.py`; `python experiments/run_experts.py`; `python experiments/run_context.py` |
| [D — Disaggregation and KV transfer](lab-d-disaggregation-kv-transfer/) (transfer measured on local CPU processes, fleet simulated; BREAK: `starter/bugged_link_report.py`) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_transfer.py`; `python experiments/run_fleet.py`; `python experiments/run_break.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). The labs do not import each other. Labs B and D use CPU
`torch` and start two local processes. The source trace of §09 is split: the tensor-parallel part is in
the report of Lab B and the KV-connector part is in the report of Lab D (2h in total, counted once).
