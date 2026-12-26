# Module 13 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing lives in
`_shared/labkit.py`. All four labs are offline simulations: fake providers, a toy model,
scripted faults and a simulated clock. Their numbers describe the simulation only.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Canonical request and adapter conformance](lab-a-adapter-conformance/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_conformance.py` |
| [B — Structured-output validation ladder](lab-b-validation-ladder/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_paths.py` |
| [C — Streaming and recovery chaos](lab-c-streaming-recovery/) (BREAK: `starter/bugged_gateway.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_chaos.py` |
| [D — Replay and drift detection](lab-d-replay-drift/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_drift.py` |

Run each command from the lab directory. Each lab stands alone; do them in order.
Instructor: prefix with `LAB_IMPL=solution`.
