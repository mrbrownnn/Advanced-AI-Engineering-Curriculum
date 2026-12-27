# World Models Module 02 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md).
Shared plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Build and ablate a small RSSM](lab-a-rssm-ablation/) (BREAK: `starter/bugged_openloop.py`) | CPU | 1.75h | `python -m pytest tests -q`; `python experiments/run_ablation.py`; `python experiments/run_collapse.py` |
| [B — Imagined versus real return](lab-b-imagined-vs-real/) | CPU | 1.25h | `python -m pytest tests -q`; `python experiments/run_gap.py`; `python experiments/run_bias.py` |

Run each command from the lab directory. The labs do not depend on each other. Both need CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Both labs train real, tiny models on synthetic worlds. The numbers are measurements of these toys.
They show a mechanism. They do not predict the size of an effect in a Dreamer-class agent.
