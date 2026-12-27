# Speech Module 09 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../../advanced-ai-engineering/LABS.md).
`_shared/labkit.py` selects the implementation and writes results. The other files in `_shared/`
make synthetic audio (`voices.py`), measure it (`proxies.py`) and train a toy vocoder (`toyvoc.py`).

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Frame, sample and upsampling accounting](lab-a-frame-accounting/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_accounting.py` |
| [B — Mel contract diff harness](lab-b-mel-contract-diff/) (BREAK: `starter/bugged_extractor.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_contract_diff.py` |
| [C — Vocoder families, matched and mismatched](lab-c-vocoder-families/) | CPU (optional COLAB extension) | 4h | `python -m pytest tests -q`; `python experiments/run_families.py` |
| [D — RTF and first-audio delay](lab-d-rtf-first-audio/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_latency.py` |
| [E — Fine-tuning on predicted mels](lab-e-predicted-mel-finetune/) | CPU (real run on COLAB left to you) | 3h | `python -m pytest tests -q`; `python experiments/run_finetune.py` |

Run each command from the lab directory. Order: C imports your Lab B code, and E imports your Lab B
and Lab C code. A and D stand alone. All labs except B's tests need CPU `torch`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Keep these kinds of numbers apart in every report:

- **exact arithmetic**: frames, samples, band centres, filterbanks (Labs A and B);
- **real compute time of untrained networks on your CPU** (Lab D);
- **toy vocoders on synthetic audio** (Labs C and E): never a result about HiFi-GAN, BigVGAN or Vocos.
