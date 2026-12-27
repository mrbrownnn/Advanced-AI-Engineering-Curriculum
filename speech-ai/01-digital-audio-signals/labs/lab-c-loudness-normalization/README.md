# LAB C — Loudness Meter Parity and Normalization Safety

**Hardware**: CPU
**Effort**: 2.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 1.5).

## Situation

A data card says "all clips are normalized to -23 LUFS". Some clips are clipped, some are far
from -23, and nobody can say which. You will build a gated loudness meter that agrees with
the hand calculation, and a level step that either reaches its target or reports why not.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/loudness.py`: 400 ms blocks, energy averages, the two gates, the full meter,
   plain RMS, and an oversampled peak. The filter coefficients are provided.
2. `starter/normalize.py`: a look-ahead limiter, a normalization step with a report, and the
   Emilia-style step that ends in a peak division.

Work in that order: `gated_loudness` on block values first, then waveforms.

The two meters are **two sets of filter coefficients in your one meter**. One is designed from
the parameters that Lesson 1.5 names. The other is a fixed 48 kHz table. They are not
pyloudnorm and torchaudio.

`../_shared/toy_asr.py` is a tiny recogniser for seven synthetic sounds. It measures a symbol
error rate (SER). One version uses absolute log energies. The other subtracts each
clip's mean. No result from it is a result about a real recogniser.

## BREAK

1. Feed your meter a 300 ms clip and an int16 array. Both must raise.
2. Use the 48 kHz table on 16 kHz audio (`run_meters.py`). It returns a believable number.
   How large is the error, and which statistic would reveal it?
3. Send two copies of one clip, 9 dB apart, through `emilia_style`. Compare the outputs.

There is no planted bug in this lab. The module's planted bug is in LAB D.

## Coverage of the spec

| §06 item | Here | Left for real libraries and models |
|---|---|---|
| Hand calculation of the gates | tests | |
| pyloudnorm against torchaudio | two filter sets, one meter | both libraries, pinned, on the same real clips |
| 16 and 48 kHz, 0.5-60 s, silence fraction | experiment (60 s repeats a 15 s clip) | real clips |
| Targets -23 and -20 LUFS, limiter on/off | experiment | |
| 300 ms, int16, 9 dB copies | tests and experiment | the same calls to pyloudnorm |
| Paired WER for gain and clipping | toy SER | a small pretrained ASR model, paired per utterance |

## Run

```bash
cd 01-digital-audio-signals/labs/lab-c-loudness-normalization
python -m pytest tests -q
python experiments/run_meters.py       # writes results/<stamp>-meters/
python experiments/run_normalize.py    # writes results/<stamp>-normalize/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
