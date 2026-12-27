# Speech Module 11 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared
plumbing (implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Commit policy and chunk-size frontier](lab-a-commit-policy-frontier/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_frontier.py` |
| [B — Measure an encoder's true lookahead](lab-b-true-lookahead/) (BREAK: `starter/bugged_stream.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_lookahead.py`; `python experiments/run_chunk_sizes.py` |
| [C — Capacity and lag slope under load](lab-c-capacity-lag/) (BREAK: `starter/bugged_session.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_load.py`; `python experiments/run_encoder_timing.py` |
| [D — Endpointing, streaming TTS, and playout](lab-d-endpoint-playout/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_endpointing.py`; `python experiments/run_playout.py` |

Run each command from the lab directory. The labs do not depend on each other. Lab B needs CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

There is no recorded speech in these labs. Keep the kinds of numbers apart in every report:

- **exact**: mask arithmetic, latency intervals, packet release order;
- **measured on a toy**: a tiny encoder trained on synthetic frames, and its timing on your CPU;
- **simulated**: recogniser output, compute times, networks and conversations drawn from stated rules.
  Such a result is about the rules, never about a named product or checkpoint.
