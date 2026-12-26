# Module 24 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Manifest compiler and matched workload](lab-a-manifest-compiler/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_compile.py`; `python experiments/run_matching.py` |
| [B — Dense versus MoE topology simulator](lab-b-moe-topology/) (BREAK: `starter/bugged_rebalance.py`) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_topology.py`; `python experiments/run_hot_experts.py` |
| [C — Bottleneck transitions and conditional cost](lab-c-limiter-cost/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_limiters.py`; `python experiments/run_goodput.py`; `python experiments/run_threshold.py` |
| [D — Runtime cache-path reconciliation](lab-d-cache-path-reconciliation/) | CPU, plus a source trace | 3h | `python -m pytest tests -q`; `python experiments/run_reconcile.py`; answer `report.md` |

Run each command from the lab directory. The labs do not import each other; Lab C repeats the
Lab A counts as constants. Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

These labs mix three kinds of numbers. Keep them apart in every report:

- **exact arithmetic** from a pinned config: parameters, bytes per token, pages;
- **assumed inputs**: bandwidth, FLOP rates, memory plans, prices, popularity, synthetic run records;
- **simulated results** that follow from those inputs. None of them measures a GPU or a real model.
