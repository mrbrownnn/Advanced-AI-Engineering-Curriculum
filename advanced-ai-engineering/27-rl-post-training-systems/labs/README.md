# Module 27 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Estimator workbench](lab-a-estimator-workbench/) (BREAK: `starter/bugged_trainer.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_enumeration.py`, `run_clip.py`, `run_entropy.py` |
| [B — Planted verifier and independent audit](lab-b-planted-verifier/) (reuses Lab A) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_rewards.py`; `python experiments/run_ablations.py lengths` (then `kl`, `reach`) |
| [C — RL step simulator](lab-c-rl-step-simulator/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_staleness.py`, `run_controls.py` |
| [D — Pinned verl trace and log-prob mismatch](lab-d-verl-trace-mismatch/) | TRACE, optional CPU part | 2h + 3.5h | answer `report.md`; optional: `python -m pytest tests -q`, `python experiments/run_mismatch.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). Lab B imports `estimators.py` from Lab A, so finish
that file first. Labs A to C need NumPy; Labs B and D also need CPU PyTorch.

Lab B trains a toy policy and Lab C simulates time. Neither says anything about the numbers
you would get with a language model or a GPU cluster.
