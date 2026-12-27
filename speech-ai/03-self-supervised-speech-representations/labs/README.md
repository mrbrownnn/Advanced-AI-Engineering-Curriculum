# Speech Module 03 Labs

Scaffolding for README §06. Shared plumbing lives in `_shared/`: `labkit.py` (implementation
selection, append-only result writer), `convstack.py` (toy convolutional front end) and
`toyssl.py` (toy pre-trained encoders on synthetic feature sequences). You do not edit it.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Frame arithmetic and config audit](lab-a-frame-arithmetic/) (BREAK: `starter/bugged_stream.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_frame_audit.py` |
| [B — Masking and objective calibration](lab-b-masking-objectives/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_calibration.py` |
| [C — Layer probing with a weighted sum](lab-c-layer-probing/) | CPU | 5h | `python -m pytest tests -q`; `python experiments/run_probes.py` |
| [D — Low-label CTC fine-tuning policies](lab-d-low-label-ctc/) | CPU | 6h | `python -m pytest tests -q`; `python experiments/run_policies.py` |
| [E — Batch and normalization parity](lab-e-batch-parity/) (BREAK: `starter/bugged_batcher.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_parity.py` |

Run each command from the lab directory. The labs do not depend on each other. All labs need CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

§06 lists a GPU for labs C and D. The packages run their mechanism on tiny encoders that train
in seconds on a CPU. Keep three kinds of numbers apart in every report:

- **exact arithmetic**: frame counts, masked fractions, loss values on given tensors;
- **toy measurements**: real training runs of tiny models on synthetic sequences. They are
  results about the toy, never results of wav2vec 2.0, HuBERT or WavLM;
- **real-model measurements**: yours to add. Each lab README lists the steps.
