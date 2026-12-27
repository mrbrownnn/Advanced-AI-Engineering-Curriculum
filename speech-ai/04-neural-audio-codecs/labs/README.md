# Speech Module 04 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md). Shared
plumbing lives in `_shared/`: implementation selection and the result writer (`labkit.py`), synthetic
audio (`synth.py`), and the toy codecs.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Token contract audit](lab-a-token-contract-audit/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_audit.py` |
| [B — VQ, RVQ, and FSQ from scratch](lab-b-vq-rvq-fsq/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_recipes.py` |
| [C — Bitrate frontier and entropy gap](lab-c-bitrate-entropy/) | CPU (optional COLAB extension) | 4h | `python -m pytest tests -q`; `python experiments/run_frontier.py`; `python experiments/run_dropout.py` |
| [D — Semantic versus acoustic level probe](lab-d-semantic-acoustic-probe/) | CPU (optional COLAB extension) | 4h | `python -m pytest tests -q`; `python experiments/run_probe.py` |
| [E — Low frame rate, crops, and chunk parity](lab-e-frame-rate-chunk-parity/) (BREAK: `starter/bugged_stream.py`) | CPU (optional COLAB extension) | 4h | `python -m pytest tests -q`; `python experiments/run_crops.py`; `python experiments/run_parity.py` |

Run each command from the lab directory. Do LAB B before C, D and E: their experiments import
your `quantizers.py`. LABs B to E use CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

All audio is synthetic: vowel-like tones, noise and chords from seeded parameters. A "speaker" is a set
of numbers. The codecs are toys that keep one mechanism each. No number from these labs is a
measurement of EnCodec, DAC, Mimi or any other published codec. Each lab README lists what
remains to be done on the real one.
