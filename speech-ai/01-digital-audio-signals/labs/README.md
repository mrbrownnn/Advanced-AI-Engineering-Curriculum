# Module 01 Labs

Scaffolding for README §06. The layout and the learner flow follow the core track's
[LABS.md](../../../advanced-ai-engineering/LABS.md). Shared files are in `_shared/`:
`labkit.py` (implementation selection, append-only result writer), `signals.py` (tones and
formant-like utterances), and `toy_asr.py` (a toy recogniser for Labs C and D).

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Alias and resampler parity](lab-a-alias-resampler-parity/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_alias.py`; `python experiments/run_response.py` |
| [B — Quantization, dither, and feature-dither parity](lab-b-quantization-dither/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_sqnr.py`; `python experiments/run_feature_dither.py` |
| [C — Loudness meter parity and normalization safety](lab-c-loudness-normalization/) | CPU | 2.5h | `python -m pytest tests -q`; `python experiments/run_meters.py`; `python experiments/run_normalize.py` |
| [D — Ingestion contract guard and release](lab-d-ingestion-guard/) (BREAK: `starter/bugged_ingest.py`) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_guard.py`; `python experiments/run_cost.py` |

Run each command from the lab directory. Labs A, B, and C are independent. Lab D calls your
`integrated_lufs` from Lab C.
Packages: numpy, scipy, pyyaml, pytest, hypothesis.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

All audio is synthetic and seeded. Library names in these labs refer to parameter models of
their documented defaults. No library, recording, or pretrained model was run. Each lab README lists
what you must repeat with the real ones.
