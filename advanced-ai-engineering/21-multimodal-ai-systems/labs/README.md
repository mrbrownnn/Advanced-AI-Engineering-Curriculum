# Module 21 labs — Multimodal AI Systems

Spec: [README §06](../README.md#06-engineering-labs). All labs run on a CPU, offline, with
no model downloads. Simulated numbers are never measurements of real systems.

| Lab | Hardware | Effort | Run (from the lab folder) |
|---|---|---|---|
| [A — Stage ledger and token accountant](lab-a-ledger-token-accountant/README.md) | CPU | 3h | `python -m pytest tests -q && python experiments/run_ledger.py` |
| [B — Padding, encoder budget, cache identity](lab-b-padding-budget-cache/README.md) | CPU | 3.5h + 2h trace | `python -m pytest tests -q && python experiments/run_batching.py` |
| [C — Stream alignment and quality boundary](lab-c-alignment-quality-boundary/README.md) | CPU | 3h | `python -m pytest tests -q && python experiments/run_boundary.py` |
| [D — Discriminating OOM diagnosis](lab-d-oom-diagnosis/README.md) | CPU | 3.5h | `python -m pytest tests -q && python experiments/run_diagnosis.py` |

Commit `report.md` sections 1-2 before you run any experiment. Do A before D: A gives the
position counts that D uses.
