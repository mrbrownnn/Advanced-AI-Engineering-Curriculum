# Module 08 Labs

Scaffolding for README §06. Conventions: `LABS.md` in the core track,
[advanced-ai-engineering/LABS.md](../../../advanced-ai-engineering/LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Front-end contract audit](lab-a-front-end-contract/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_audit.py` |
| [B — Attention decoder length failures](lab-b-attention-length/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_lengths.py` |
| [C — Duration control and MAS](lab-c-duration-mas/) (BREAK: `starter/bugged_aligner.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_control.py`; `python experiments/run_mas.py` |
| [D — Flow-matching step sweep](lab-d-flow-step-sweep/) | CPU; the GPU sweep on real checkpoints is left to you | 4.5h | `python -m pytest tests -q`; `python experiments/run_sweep.py` |
| [E — Total-length rule](lab-e-total-length-rule/) | CPU; synthesis with a real checkpoint is left to you | 3.5h | `python -m pytest tests -q`; `python experiments/run_replay.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

All data is synthetic: symbol strings, feature vectors, and token streams from seeded code. There are no
recordings, no checkpoints, and no real voices; a "speaker" is a set of numbers. Keep two kinds of results
apart in every report:

- **exact arithmetic** of the pinned rules: frames, bytes, durations, schedules, prediction counts;
- **simulation results** from stated assumptions. They are never results of a real TTS model.
