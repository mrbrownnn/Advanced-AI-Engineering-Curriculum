# Module 08 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Replayable release and layered gate](lab-a-replayable-release-gate/) (BREAK: `starter/bugged_deletion.py`) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_replay.py`; `python experiments/run_gate_matrix.py` |
| [B — Drift without a single-score story](lab-b-drift-beyond-one-score/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_shift_grid.py`; `python experiments/run_alert_stream.py` |
| [C — Leakage and decontamination red team](lab-c-leakage-decontamination/) (BREAK: `starter/bugged_holdout.py`) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_detectors.py`; `python experiments/run_splits.py` |
| [D — Synthetic mixtures and active labeling](lab-d-synthetic-mixtures-active-labeling/) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_mixtures.py`; `python experiments/run_acquisition.py` |

Run each command from the lab directory. The labs do not import each other, so any order
works; A to D follows the lessons. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

All data is synthetic, with planted defects, duplicates and shifts, so every detector can
be scored against known truth. The numbers describe these toy worlds. They are not
measurements of real corpora, models or raters.
