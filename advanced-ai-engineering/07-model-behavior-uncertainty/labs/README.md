# Module 07 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Claim-level failure taxonomy](lab-a-claim-failure-taxonomy/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_taxonomy.py` |
| [B — Calibration under controlled shift](lab-b-calibration-under-shift/) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_shift_matrix.py` |
| [C — Abstention and consistency illusions](lab-c-abstention-consistency/) (its experiment reuses Lab B) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_routing.py` |
| [D — Release regression and conformal scope](lab-d-release-regression-conformal/) (BREAK: `starter/bugged_claim_filter.py`; one experiment reuses Lab B) | CPU | 6h | `python -m pytest tests -q`; `python experiments/run_conformal.py`; `python experiments/run_release.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). Do the labs in order.

All model outputs, confidences, judges and releases here are synthetic. The metrics,
calibration, routing and conformal code is real, and you can run it on real data. No
number produced by these labs is a measurement of a real model.
