# Speech Module 02 Labs

Scaffolding for [README §06](../README.md#06-engineering-labs). The layout and the rules are in the core track's
[LABS.md](../../../advanced-ai-engineering/LABS.md).

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Frame-count and padding conformance](lab-a-frame-conformance/) | CPU | 2h | `python -m pytest tests -q`; `python experiments/run_conformance.py` |
| [B — Rebuild three filter banks](lab-b-filter-banks/) | CPU | 2.5h | `python -m pytest tests -q`; `python experiments/run_banks.py`; `python experiments/compare_libraries.py` |
| [C — Log, floor, and chunking](lab-c-log-floor-chunking/) (BREAK: `starter/bugged_stream.py`) | CPU | 2.5h | `python -m pytest tests -q`; `python experiments/run_log_floor.py` |
| [D — Parity harness](lab-d-parity-harness/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_parity.py` |
| [E — Frame rate and augmentation budget](lab-e-frame-budget/) | CPU | 2h | `python -m pytest tests -q`; `python experiments/run_budget.py`; `python experiments/run_masks.py` |

Run each command from the lab directory. You need Python 3.10+, CPU `torch`, `numpy`, `scipy`, `pytest`,
`hypothesis`, and `pyyaml`. Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

**Do the labs in order.** Lab D uses your code from A, B and C. The experiment in C uses A and B, and
`run_masks.py` in E uses A, B and C. The tests of A, B, C and E need only their own lab.

`_shared/` holds what several labs use:

- `signals.py`: tones, noise, a loud onset, and synthetic "words" made of gliding resonances. There is no recorded
  speech, and a "speaker" is only a pitch and a resonance scale.
- `toy_asr.py` and `fixtures/`: a tiny recognizer for those words, for 80 and 128 bins, with a word error rate and a
  paired interval. `train_toy_asr.py` shows how it was made. You do not need to run it.
- `torch_frontend.py`: a second implementation of the default contract, for the parity check in Lab D.

Keep three kinds of numbers apart in every report: **exact arithmetic** (frame counts, filter weights, positions),
**measurements on your CPU** (feature differences, attention time), and **toy error rates**. No toy error rate
predicts a value for Whisper or any other real model.
