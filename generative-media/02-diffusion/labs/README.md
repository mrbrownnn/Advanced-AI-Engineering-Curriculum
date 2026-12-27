# Module 02 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md).
Shared plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Toy 2-D diffusion from scratch](lab-a-toy-diffusion/) | CPU | 1.75h | `python -m pytest tests -q`; `python experiments/run_training.py`; `python experiments/run_breaks.py` |
| [B — Sampler step-count frontier](lab-b-step-frontier/) (BREAK: `starter/bugged_sampler.py`) | CPU | 1.25h | `python -m pytest tests -q`; `python experiments/run_frontier.py`; `python experiments/run_spacing.py` |

Run each command from the lab directory. **Do LAB A first**: LAB B imports your LAB A code.
Both labs need `numpy`, `scipy`, `torch` (CPU), `pytest`, `hypothesis` and `pyyaml`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Keep three kinds of numbers apart in every report:

- **perfect-denoiser results**: the toy data has a closed-form best denoiser, so any error comes from the schedule, the conversion or the sampler;
- **trained-network results**: the same, plus training error, from one small network;
- **wall times**: real, but of a tiny network on your CPU. They say nothing about an image model.
