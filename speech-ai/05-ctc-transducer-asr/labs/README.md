# Speech Module 05 Labs

Scaffolding for README §06. Conventions: `LABS.md` in the core track (`advanced-ai-engineering/LABS.md`).
Shared plumbing lives in `_shared/`: implementation selection and the append-only result writer
(`labkit.py`), error counts and intervals (`metrics.py`), and synthetic data. It is not part of any exercise.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — CTC loss, feasibility, and n-gram decoding](lab-a-ctc-loss-decoding/) (BREAK: `starter/bugged_beam.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_loss_check.py`; `python experiments/run_decoder_grid.py` |
| [B — Subsampling, frame rate, and feasibility](lab-b-subsampling-feasibility/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_cost_feasibility.py`; `python experiments/run_wer.py` |
| [C — Transducer memory: dense, pruned, and tiled](lab-c-transducer-memory/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_memory.py`; `python experiments/run_prune_training.py` |
| [D — TDT versus RNN-T decoding and LM fusion](lab-d-tdt-fusion/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_decoding.py`; `python experiments/run_fusion.py` |
| [E — Word timestamps and aligner bias](lab-e-word-timestamps/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_timestamps.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).
Labs B-E need CPU `torch`; Lab A uses it for the reference loss.

There is no audio in this module's labs. Keep four kinds of numbers apart in every report:

- **exact arithmetic**: lattice sums, feasibility, logit bytes, joint calls;
- **real measurements on your CPU**: tensor memory and times of small PyTorch or NumPy code;
- **error rates of toys**: random features, invented words, tiny models. Never a result about a named ASR system;
- **simulated parts**, which each lab names: larger encoders in Lab D, shared-clock batching in Lab D.
