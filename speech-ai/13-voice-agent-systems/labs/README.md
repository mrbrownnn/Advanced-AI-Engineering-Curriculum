# Speech Module 13 Labs

Scaffolding for README §06. The conventions are those of the core track
([LABS.md](../../../advanced-ai-engineering/LABS.md)). Shared plumbing (implementation selection,
append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Instrumented cascaded voice loop](lab-a-cascaded-voice-loop/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_waterfall.py` |
| [B — Endpointing and VAD debounce sweep](lab-b-endpointing-sweep/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_debounce.py`; `python experiments/run_endpointing.py` |
| [C — Barge-in and echo stress test](lab-c-barge-in-echo/) (BREAK: `starter/bugged_playout.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_barge_in.py` |
| [D — Tool calls under disfluency and speculation](lab-d-tool-calls-speculation/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_policies.py` |
| [E — Full-duplex vs cascade, and an audio red team](lab-e-duplex-and-red-team/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_duplex.py`; `python experiments/run_red_team.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).
Packages: `numpy`, `scipy`, `pytest`, `pyyaml`. `torch` is needed only to retrain the toy agents of LAB E.

All sound is synthetic and every "voice" or "caller" is a set of parameters. Service times are assumed.
The results are about these assumptions. Each lab README lists what to repeat on real services.
