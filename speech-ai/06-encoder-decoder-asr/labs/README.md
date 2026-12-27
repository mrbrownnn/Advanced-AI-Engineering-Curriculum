# Speech Module 06 Labs

Scaffolding for README §06. Conventions:
[LABS.md](../../../advanced-ai-engineering/LABS.md). Shared plumbing lives in `_shared/`:
`labkit.py` (implementation selection, append-only result writer) and `wordtools.py`
(word edit distance).

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Window, token, and language audit](lab-a-window-token-audit/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_ids.py`; `python experiments/run_language.py` |
| [B — Long-form seek and guard telemetry](lab-b-seek-guard-telemetry/) (BREAK: `starter/bugged_transcribe.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_telemetry.py`; `python experiments/run_ablation.py` |
| [C — Runtime parity replay](lab-c-runtime-parity/) (needs Lab B) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_ratios.py`; `python experiments/run_parity.py` |
| [D — Hallucination suppression vs deletion](lab-d-suppression-deletion/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_tradeoff.py` |
| [E — Word timestamps at tight tolerance](lab-e-word-timestamps/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_tolerance.py` |

Run each command from the lab directory. Only `numpy`, `pytest`, `hypothesis` and
`pyyaml` are needed. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

**No lab runs Whisper.** All audio and all token streams are synthetic, and the
"checkpoints" are toys that keep one mechanism each. Keep three kinds of numbers apart in
every report:

- **exact**: token ids, seek arithmetic, guard predicates, compression ratios of real strings;
- **measured on a toy**: a result about that toy and its assumptions, listed in the provided file;
- **measured on a real checkpoint**: your job. Each lab README lists the steps.
