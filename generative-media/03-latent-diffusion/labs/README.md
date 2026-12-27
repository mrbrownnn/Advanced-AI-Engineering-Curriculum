# Generative Media Module 03 Labs

Scaffolding for [README §06](../README.md#06-engineering-labs). Shared plumbing (implementation
selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — VAE reconstruction ceiling](lab-a-reconstruction-ceiling/) (BREAK: `starter/bugged_codec.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_ceiling.py`; `python experiments/run_contract_breaks.py` |
| [B — Guidance sweep frontier](lab-b-guidance-frontier/) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_sweep.py`; `python experiments/run_breaks.py` |

Run each command from the lab directory. The labs do not depend on each other. Both need
`numpy`, `pytest`, `hypothesis`, and `pyyaml`. Lab A also needs CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Both labs use toys that keep the mechanism: a tiny autoencoder in Lab A, and a denoiser with an
exact formula in Lab B. Their numbers say nothing about the size of an effect in Stable
Diffusion. Each lab README lists what is left to do on a real checkpoint.
