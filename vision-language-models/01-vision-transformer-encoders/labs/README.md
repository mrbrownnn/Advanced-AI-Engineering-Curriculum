# Vision-Language Module 01 Labs

Scaffolding for README §06. Conventions: `LABS.md` in the core track (`advanced-ai-engineering/LABS.md`).
Shared plumbing lives in `_shared/`: implementation selection and the append-only result writer
(`labkit.py`), drawn images, resizing, and two toy encoders. It is not part of any exercise.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Reproduce and break the pixel contract](lab-a-pixel-contract/) (BREAK: `starter/bugged_levels.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_resize_backends.py`; `python experiments/run_faults.py` |
| [B — Geometry policies on screenshots and photos](lab-b-geometry-policies/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_policies.py`; `python experiments/run_breaks.py` |
| [C — Patch grids and position interpolation](lab-c-position-interpolation/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_patchify.py`; `python experiments/run_resolution.py` |
| [D — Predicted FLOPs versus measured latency](lab-d-flops-latency/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_latency.py` |
| [E — Serving parity harness](lab-e-parity-harness/) (reuses your Lab A) | CPU | 2h | `python -m pytest tests -q`; `python experiments/run_parity.py` |

Run each command from the lab directory. Labs A to D do not depend on each other. Lab E imports `pixels.py` from Lab A.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).
All labs need CPU `torch`. Pillow, torchvision, `transformers` and `timm` are not needed.

Every image is drawn by seeded code. Keep four kinds of numbers apart in every report:

- **exact arithmetic**: normalized values, kept fractions, patch counts, FLOPs;
- **real numerics on your CPU**: resize differences, position kernels, BF16 rounding, times and tensor memory;
- **behaviour of toys**: cosines and accuracy of `toy-clip` and `toy-siglip`, and the text probe. Never a result about CLIP or SigLIP;
- **stand-ins**, which each lab names: the 8-bit resizer for Pillow, golden arrays for a pinned processor.
