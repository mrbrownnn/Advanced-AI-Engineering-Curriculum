# LAB B — Mel Contract Diff Harness

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 9.5, Incident 09.1).

## Situation

A vocoder accepts any matrix with the right number of bands. The team wants a gate in CI that says
"this extractor does not match this vocoder" before anyone listens. You will build the extractor
for any twelve-field contract, then the diff, then the gate.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/melspec.py`: both mel scales, band points, filterbank and log-mel.
2. `starter/diff.py`: field diff, per-band diff, CI verdict.

Provided, read them: `contract.py` holds the contract class, the three presets from Lesson 9.5 and
the STFT. `labs/_shared/voices.py` makes the audio: synthetic vowels, noise bursts and pauses.

**librosa and torchaudio are not installed here.** You reimplement their *conventions* as the lesson
lists them. Your matrices should match the libraries, but this lab does not prove that. Labs C and E
reuse your `melspec.py`, so finish it first.

One detail is left out: HiFi-GAN and BigVGAN add 1e-9 inside the square root of the magnitude. With
Slaney norm this stays below their log floor.

## BREAK

1. The experiment changes one field at a time. The hypothesis fails if a field other than the floor
   moves no band by 0.1 nat. Predict which field comes closest.
2. Planted bug: `starter/bugged_extractor.py` serves several vocoders from one process. Shapes are
   right, a single-vocoder test passes, and some callers get wrong values. It imports your
   `filterbank`, so get that right first. Find the cause by measuring and fix it in place.
   `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| HiFi-GAN, BigVGAN, Vocos contracts | conventions in NumPy | the real `librosa.filters.mel` and `torchaudio.transforms.MelSpectrogram` on the same clip |
| Fields: all twelve | experiment | your own TTS checkpoint's contract, with file and line |
| `torch.stft` without `return_complex` | run on the installed PyTorch | the same call on 1.13.1 |
| librosa positional call | not run | 0.8.x, 0.9.0, 0.9.2 and 0.10+ in separate environments |
| Audio | synthetic | one real utterance you may use |

## Run

```bash
cd 09-neural-vocoders/labs/lab-b-mel-contract-diff
python -m pytest tests -q
python experiments/run_contract_diff.py     # writes results/<stamp>-contract-diff/
```

## Submit

`report.md`, your `starter/` with the repaired extractor, and the `results/` directory you cite.
