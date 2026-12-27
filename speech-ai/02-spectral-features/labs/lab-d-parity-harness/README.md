# LAB D — Cross-Library Parity Harness and Checkpoint Contract

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#lab-d--cross-library-parity-harness-and-checkpoint-contract) (Lessons 2.5 and 2.6, Incident 02.1).

## Situation

A team swapped its frontend for a faster one. The shapes match after two fixes and the
model runs, but its error rate went up. Comparing the final matrices shows "a difference"
and nothing more. You will build a harness that names the first stage where two frontends
disagree. Then you will change one field at a time and see which ones a recognizer notices.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/parity.py`, in this order: `run_stages`, `stage_diffs`, `first_divergent`,
`extract_batch`, `mfcc`. The `Contract` class is provided.

You need your finished Labs A, B and C. Import `window`, `pad`, `power_spectrogram`
from `framing`, `filter_bank` from `banks`, and `log_energy`, `DROP` from `logfloor`.

Provided in `../_shared/`:

- `torch_frontend.py`: a second implementation of the default contract, in torch and float32.
  It plays the part of the other library.
- `toy_asr.py` with two "checkpoints", for 80 and 128 bins, trained on synthetic words.
  **Their error rates predict nothing about Whisper.**

## BREAK

The experiment runs all three. Predict each one first.

1. 80-bin features into the 128-bin checkpoint.
2. The last frame is not dropped.
3. A quiet clip shares a batch with a loud one, and the peak is taken over the batch.

This lab has no planted bug. Lab C has one.

## Coverage of the spec

| §06 item | Here | Left for real libraries and checkpoints |
|---|---|---|
| Stage-wise harness | built and tested | |
| Whisper reference, Hugging Face extractor | your numpy path and a torch path of the same contract | wrap both real extractors so that they return `STAGES` |
| torchaudio pipeline | its defaults from the Lesson 2.6 table, as contract fields | run the real transform |
| Each field toggled, first divergent stage | measured | |
| WER, paired interval, 80 and 128 bins | toy recognizers | `whisper-tiny` (80) and a 128-bin checkpoint on real clips |
| Extractor latency | wall clock of two CPU paths on your machine | your serving hardware |
| MFCC (Lesson 2.5) | `mfcc`, checked by tests | diff against your library's MFCC |

## Run

```bash
cd 02-spectral-features/labs/lab-d-parity-harness
python -m pytest tests -q
python experiments/run_parity.py           # writes results/<stamp>-parity/
```

## Submit

`report.md` with the contract manifest, your `starter/parity.py`, and the `results/`
directory you cite.
