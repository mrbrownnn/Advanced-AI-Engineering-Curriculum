# Module 37 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

In every lab the "agents" are scripted, seeded programs with explicit token costs. The labs
teach how to measure; no number from them describes a real model.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Equal-budget baseline and capability ceiling](lab-a-equal-budget/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_arms.py` |
| [B — Context-passing regimes and seeded-fact recall](lab-b-context-passing/) (includes a source trace) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_regimes.py` |
| [C — Error cascades and verifier correlation](lab-c-verifier-cascades/) (BREAK: `starter/bugged_pipeline.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_cascades.py` |
| [D — Trajectory attribution under seeded ground truth](lab-d-attribution/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_attribution.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). The labs do not depend on each other.
