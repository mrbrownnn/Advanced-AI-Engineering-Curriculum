# LAB C — Vocoder Families under Matched and Mismatched Contracts

**Hardware**: CPU (optional COLAB extension with the released checkpoints)
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 9.4 and 9.6).

## Situation

You must recommend a vocoder family. The comparison is easy to spoil: one model gets the wrong mel,
or one metric is blind to the damage. You will write the objective, the Fourier head and the paired
metrics, then run a small comparison where every mismatch is known.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Finish [LAB B](../lab-b-mel-contract-diff/) first. This lab imports your `melspec.py`.

1. `starter/losses.py`: the HiFi-GAN losses as the pinned code returns them, and the period grid.
2. `starter/fourier_head.py`: the head split, the overlap-add inverse STFT with its envelope
   check, and Snake.
3. `starter/metrics.py`: mel L1, log-f0 RMSE, voicing error and a paired bootstrap over speakers.

Provided, read them: `render.py` has the two toy heads. `labs/_shared/toyvoc.py` trains the shared
backbone. `labs/_shared/proxies.py` tracks f0 and measures a spectral distance that uses no mel.

**The vocoders are toys.** A small regression network maps log-mel frames to magnitude, f0 and
voicing. The *time-domain* head drives an oscillator with the predicted f0. The *Fourier* head uses
the predicted magnitude and only estimates the phase. There is no adversarial training: your losses
are tested, not used. Nothing here is a result about HiFi-GAN, BigVGAN or Vocos.

## BREAK

Singing is never in the training set. The spec predicts a larger log-f0 RMSE for the Fourier head
there. Before you accept or reject it, look at `clips with f0` and at the voicing error. Which clips
does log-f0 RMSE not count?

There is no planted bug in this lab.

## Coverage of the spec

| §06 item | Here | Left for the released checkpoints |
|---|---|---|
| HiFi-GAN V1, BigVGAN v2 (both f_max), Vocos | two toy heads x two contracts | the four checkpoints, commits and configs recorded |
| Matched and mismatched mels | six conditions | the same conditions |
| Read, expressive, singing | synthetic slices, 6 held-out speakers | held-out speech you may use |
| Mel L1, log-f0 RMSE, voicing error | measured | the same, with a published f0 tracker |
| Automatic MOS proxy | not run; a spectral distance instead | one named and pinned predictor |
| Blind listening panel | `--wav` saves toy clips to practise on | a panel (Speech Module 12) |

## Run

```bash
cd 09-neural-vocoders/labs/lab-c-vocoder-families
python -m pytest tests -q
python experiments/run_families.py          # about 20 s; writes results/<stamp>-families/
python experiments/run_families.py --wav    # also saves 16-bit clips
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
