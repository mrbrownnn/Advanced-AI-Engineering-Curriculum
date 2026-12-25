# Module 17 Labs — Harness Evolution

Specs are in [README §06](../README.md#06-engineering-labs). All labs run on CPU, offline,
on synthetic data. Fill and commit `report.md` §1-2 before running any experiment.

| Lab | Hardware | Effort | Run (from the lab folder) |
|---|---|---|---|
| [A — Manifest and compatibility gate](lab-a-manifest-compat-gate/README.md) | CPU | 3h | `python experiments/run_attribution.py` |
| [B — Paired migration report](lab-b-paired-migration-report/README.md) | CPU | 3h | `python experiments/run_migration.py` |
| [C — Optimizer under holdout governance](lab-c-optimizer-holdout/README.md) | CPU | 3h + 2h trace | `python experiments/run_optimizer.py` |
| [D — Canary and rollback](lab-d-canary-rollback/README.md) | CPU | 3h | `python experiments/run_canary.py` |

Tests: `python -m pytest tests -q` from each lab folder. They fail with hints until you
write `starter/`. The labs do not import each other.
