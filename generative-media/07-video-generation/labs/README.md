# Module 07 Labs

Scaffolding for README §06. The lab layout and rules follow the core track's
[LABS.md](../../../advanced-ai-engineering/LABS.md). Shared plumbing (implementation
selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Token budget and attention pattern bench](lab-a-token-budget/) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_budget.py`; `python experiments/run_scaling.py`; `python experiments/run_motion.py` |
| [B — Temporal artifact localization](lab-b-temporal-artifacts/) (BREAK: `starter/bugged_stream.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_decode.py`; `python experiments/run_extension.py` |

Run each command from the lab directory. The labs do not depend on each other. Lab A needs
CPU `torch`; Lab B needs only NumPy. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

No lab loads a real video model. Lab A mixes arithmetic, assumed throughput, and real CPU
timings, and says which is which. Every video in Lab B is a synthetic moving square, and
its denoiser and autoencoder are simulations.
