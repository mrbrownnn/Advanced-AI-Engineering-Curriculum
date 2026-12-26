# Module 23 labs — Observability and Reliability

Specs: [module README §06](../README.md#06-engineering-labs). All labs run on a CPU, offline,
on synthetic data. Simulated numbers are not measurements of any real system.

| Lab | Folder | Hardware | Effort | Experiment (run inside the folder) |
|---|---|---|---|---|
| A — Signal contract and pinned source trace | `lab-a-signal-contract` | CPU | 3h, source trace separate | `python experiments/run_signals.py` |
| B — Sampling and censoring | `lab-b-sampling-censoring` | CPU | 3h | `python experiments/run_sampling.py` |
| C — Offered SLI and burn alerts | `lab-c-slo-burn-alerts` | CPU | 3h | `python experiments/run_alerts.py` |
| D — Calibrated quality, delayed labels | `lab-d-delayed-labels` | CPU | 3h | `python experiments/run_quality.py` |
| E — Delayed autoscaling replay | `lab-e-autoscaling-replay` | CPU | 3h | `python experiments/run_replay.py` |
| F — Startup phases, idle policy, sharing | `lab-f-startup-idle-sharing` | CPU | 3h | `python experiments/run_policy.py` |

In every lab: commit `report.md` §1-2, implement `starter/` until `python -m pytest tests -q`
passes, run the experiment, then finish the report. Dependencies: `numpy`, `pytest`,
`pyyaml`.
