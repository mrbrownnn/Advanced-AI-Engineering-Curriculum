# Generative Media Module 06 Labs

Scaffolding for [README §06](../README.md#06-engineering-labs). The layout and the rules are in the core track's
[LABS.md](../../../advanced-ai-engineering/LABS.md).

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Control surfaces](lab-a-control-surfaces/) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_guidance.py`; `python experiments/run_control.py` |
| [B — Metric noise floor and serving frontier](lab-b-noise-floor-frontier/) (BREAK: `starter/bugged_fid.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_noise_floor.py`; `python experiments/run_frontier.py` |

Run each command from the lab directory. You need Python 3.10+, CPU `torch`, `numpy`, `pytest`, and `pyyaml`.
The labs do not depend on each other. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

`_shared/` holds what both labs use:

- `shapes.py`: synthetic 16x16 images of a disc, a square, a cross, or a ring. A "prompt" is the name of a shape.
- `nets.py`: a small U-Net denoiser and a joint image/prompt encoder.
- `fixtures/`: trained weights and features. `train_fixtures.py` shows how they were made. You do not need to run it.

Keep three kinds of numbers apart in every report: **exact arithmetic** (denoiser work), **real measurements of toy
models** (alignment, FID, edge agreement), and **simulated times** (every latency in Lab B). None of them predicts a
value for a production model.
