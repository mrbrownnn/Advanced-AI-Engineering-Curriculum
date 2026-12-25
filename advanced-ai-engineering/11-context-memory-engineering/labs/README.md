# Module 11 Labs

Scaffolding for [README §06](../README.md#06-engineering-labs). Conventions: [LABS.md](../../LABS.md).
No lab calls a hosted model. `_shared/toytok.py` is a toy tokenizer and chat protocol, and Labs B and D
use small synthetic readers. Their numbers describe the simulation, never a real model.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Context accountant and admission gate](lab-a-context-accountant/) (BREAK: `starter/bugged_margin.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_admission.py` |
| [B — Effective-context phase surface](lab-b-effective-context-surface/) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_surface.py` |
| [C — Versioned memory lifecycle](lab-c-versioned-memory/) (BREAK: `starter/bugged_read.py`) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_lifecycle.py` |
| [D — Compaction and memory regression](lab-d-compaction-regression/) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_{compaction,stages,latency}.py` |

Run each command from the lab directory. Each lab stands alone; do them in any order.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

`_shared/labkit.py` selects the implementation and writes results. It also puts the lab's `fixtures/`
on the import path, because the provided simulators live there.
