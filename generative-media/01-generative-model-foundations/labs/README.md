# Module 01 Labs

Scaffolding for README §06. The layout and the learner flow follow the core track's
[LABS.md](../../../advanced-ai-engineering/LABS.md). Shared plumbing (implementation
selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — VAE rate, distortion, and posterior collapse](lab-a-vae-rate-distortion/) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_rate_distortion.py`; `python experiments/run_collapse.py` |
| [B — Mode coverage: GAN vs VAE](lab-b-mode-coverage/) (BREAK: `starter/bugged_evaluator.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_families.py`; `python experiments/run_fid_break.py`; `python experiments/run_d_steps.py` |

Run each command from the lab directory. Do Lab A first: the VAE in Lab B calls your
`gaussian_kl` and `reparameterize` from Lab A. The Lab B tests do not need Lab A.
Packages: numpy, pyyaml, pytest, and CPU torch.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

The models are really trained and really measured, but on tiny synthetic data. A result
here is about these models and this data, not about image generators.
