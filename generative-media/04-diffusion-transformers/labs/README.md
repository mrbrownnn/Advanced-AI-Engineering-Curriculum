# Generative Media Module 04 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.
Both labs need CPU `torch` in addition to `numpy`, `scipy`, `pytest`, `hypothesis` and `pyyaml`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — A tiny DiT from scratch](lab-a-tiny-dit/) (BREAK: `starter/bugged_init.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_accounting.py`; `python experiments/run_breaks.py` |
| [B — Resolution and sampling cost profile](lab-b-cost-profile/) (BREAK: `starter/bugged_sampler.py`) | CPU (optional GPU script) | 1.5h | `python -m pytest tests -q`; `python experiments/run_cpu_profile.py`; `python experiments/run_simulated_service.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

These labs mix three kinds of numbers. Keep them apart in every report:

- **exact arithmetic**: tokens, parameters, FLOPs, score bytes;
- **real measurements of small random or toy models on your CPU**: never a prediction for a GPU or for image quality;
- **simulated times and memory limits** from assumed constants: a result about the assumptions.
