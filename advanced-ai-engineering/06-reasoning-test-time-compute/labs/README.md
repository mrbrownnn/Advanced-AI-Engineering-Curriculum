# Module 06 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Sequential budget sweep and faithfulness probe](lab-a-budget-sweep-faithfulness/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_sweep.py` |
| [B — Self-consistency, pass@k and correlated error](lab-b-self-consistency-passk/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_passk.py` |
| [C — Verifier-guided search under adversarial candidates](lab-c-verifier-guided-search/) (BREAK: `starter/bugged_best_of_n.py`) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_search.py` |
| [D — Adaptive budget controller under cost and SLO](lab-d-adaptive-budget-controller/) (reuses Lab B `workpath.py`) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_controller.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

Each run keeps `raw.jsonl` under 2 MB by writing a fixed subset of items. The numbers in
`result.yaml` always use all items. Add `--raw-all` to write every row, for example to
recompute an aggregate yourself.

**All four labs are simulations.** The solvers, verifiers and workloads in `fixtures/` are
small seeded programs. They keep the mechanism (repeated errors, noisy scores, queues) and
let you set accuracy, dependence and cost. Their numbers say nothing about a real model.
Each lab README lists what you still have to do with a real model for the full §06 artifact.
Every fixture keeps ground truth apart from what a deployed system can see: oracle numbers
such as pass@k use it, selectors and routers must not.
