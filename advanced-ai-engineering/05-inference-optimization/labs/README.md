# Module 05 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Attention parity and shape-regime map](lab-a-attention-shape-map/) | CPU (optional COLAB extension) | 4h | `python -m pytest tests -q`; `python experiments/run_shape_map.py` |
| [B — Fusion and Triton resource trade-off](lab-b-fusion-tradeoff/) | CPU (optional COLAB extension) | 4h | `python -m pytest tests -q`; `python experiments/run_fusion_sweep.py` |
| [C — Quantized artifact](lab-c-quantized-artifact/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_quant_matrix.py` |
| [D — Speculative decoding reward/cost](lab-d-speculative-ledger/) (BREAK: `starter/bugged_service.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_enumeration.py`; `python experiments/run_surface.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

These labs mix three kinds of numbers. Keep them apart in every report:

- **exact arithmetic**: bytes, fractions, the online softmax state;
- **real measurements of NumPy on your CPU**: never a prediction for a GPU kernel;
- **simulated times** from stated assumptions: a result about the assumptions.
