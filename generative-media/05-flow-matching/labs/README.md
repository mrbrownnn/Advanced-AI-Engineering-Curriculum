# Generative Media Module 05 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md) in the
core track. Shared plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Toy flow matching and the NFE frontier](lab-a-nfe-frontier/) | CPU | 1.75h | `python -m pytest tests -q`; `python experiments/run_frontier.py`; `python experiments/run_breaks.py` |
| [B — One round of reflow](lab-b-reflow-ledger/) (BREAK: `starter/bugged_pairs.py`) | CPU | 1.25h | `python -m pytest tests -q`; `python experiments/run_reflow.py`; `python experiments/run_ablation.py` |

Run each command from the lab directory. **Lab B imports your Lab A code**, so finish A first.
Both labs need CPU `torch`: they train small networks. Instructor: prefix with `LAB_IMPL=solution`.

The networks are really trained and really sampled, on a 2-D toy target. The results show the
mechanism. They say nothing about the size of an effect in an image model.
