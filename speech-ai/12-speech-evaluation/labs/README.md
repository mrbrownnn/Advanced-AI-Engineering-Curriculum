# Speech Module 12 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md).
Shared plumbing (implementation selection, append-only result writer) lives in
`_shared/labkit.py`. You need Python 3.10+, `numpy`, `scipy`, `pytest` and `pyyaml`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Versioned WER harness and normalizer sensitivity](lab-a-wer-harness/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_sensitivity.py`; `python experiments/run_break.py` |
| [B — Aggregation rules and paired intervals](lab-b-aggregation-intervals/) (BREAK: `starter/bugged_cluster.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_rules.py`; `python experiments/run_intervals.py` |
| [C — Listening test vs a pinned MOS predictor](lab-c-listeners-vs-predictor/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_panel.py`; `python experiments/run_ranking.py` |
| [D — TTS panel and speed report](lab-d-tts-panel-speed/) (needs Lab A; BREAK: `starter/bugged_loadtest.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_panel.py`; `python experiments/run_speed.py` |

Run each command from the lab directory. Lab D imports your Lab A `harness.py`; the others
stand alone. Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Keep three kinds of numbers apart in every report:

- **exact arithmetic**: edit distance, normalizer output, aggregation rules, percentiles;
- **toy measurements**: small trained models on synthetic sounds (the predictor in Lab C, the
  embedders in Lab D). They show a mechanism, not the quality of a real model;
- **simulated data** from stated assumptions: error counts, listeners, transcripts, server times.
