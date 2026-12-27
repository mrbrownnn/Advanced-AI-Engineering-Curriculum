# Speech Module 07 Labs

Scaffolding for README §06. Conventions: `LABS.md` in the `advanced-ai-engineering` track.
Shared plumbing lives in `_shared/`: `labkit.py` selects the implementation and writes results,
`vadkit.py` makes audio and the toy VAD, `diarkit.py` (Lab B), `segkit.py` (Lab C), `pipekit.py` (Lab D), and `slotkit.py` (Lab E) simulate speakers, chunks, a pipeline, and slot output.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — VAD state machine and window-size replay](lab-a-vad-state-machine/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_window_protocol.py`; `python experiments/run_segment_rules.py` |
| [B — Embeddings and the clustering threshold](lab-b-embedding-threshold/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_threshold_sweep.py` |
| [C — Powerset segmentation and the slot cap](lab-c-powerset-slot-cap/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_losses.py` |
| [D — Pinned pipeline trace and the scoring matrix](lab-d-pipeline-scoring-matrix/) (BREAK: `starter/bugged_long_file.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_scoring_matrix.py` |
| [E — Streaming diarization above the slot cap](lab-e-streaming-slot-linker/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_slot_cap.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Everything here is synthetic: generated audio, simulated speakers, tiny models trained in
seconds. The labs keep the mechanism of the real systems and none of their accuracy. Never put a
number from these runs next to a published DER, EER, or AUC. Each lab README lists the steps
that remain for the real models.
