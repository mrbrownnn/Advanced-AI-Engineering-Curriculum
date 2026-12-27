# LAB B — Quantization, Dither, and Feature-Dither Parity

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 1.2).

## Situation

A team moves a feature recipe from int16 samples to float samples and keeps every constant.
The code runs and the feature shapes are right. The model gets worse. Before you can judge
the recipe you need two things: a quantizer whose noise you understand, and an extractor
that shows what a dither constant does on each scale.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/quantize.py`: the step, the SQNR formula, a quantizer with RPDF and TPDF dither,
   and two measurements of the error.
2. `starter/features.py`: a small Kaldi-style log-mel extractor with dither, a conversion for
   dither constants, and a difference table by frame level. The mel matrix, the frames, and
   the window are provided.

The word dither names two different things here. In `quantize.py` it is added before
rounding and protects a quiet signal. In `features.py` it is added before the logarithm and
protects silent frames.

## BREAK

1. Requantize a -80 dBFS sine to 16 bits with no dither (`run_sqnr.py`). Read the flatness and
   the harmonic lines, not only the SQNR.
2. Pass float samples and int16-valued samples to the same extractor with `dither=1.0`
   (`run_feature_dither.py`). One of them is ruined. Nothing raises.
3. Set `FLOOR = 0` in a scratch copy, turn dither off, and find the first non-finite feature.

There is no planted bug in this lab. The module's planted bug is in LAB D.

## Coverage of the spec

| §06 item | Here | Left for the real toolkits |
|---|---|---|
| Bit depth, dither type, level 0 to -90 dBFS | experiment | |
| SQNR, error spectrum flatness | experiment | |
| Feature dither 0, 1/32768, 1.0 on float input | experiment on a teaching extractor | Kaldi and `torchaudio.compliance.kaldi` at pinned commits |
| L2 difference by frame RMS, floor hits | experiment | the same table on real clips |
| Kaldi-compliant parity | not claimed | compare your extractor with torchaudio, dither off, on one clip |

`FLOOR` is the float32 epsilon. Check the floor of the toolkit you use at its pinned commit.

## Run

```bash
cd 01-digital-audio-signals/labs/lab-b-quantization-dither
python -m pytest tests -q
python experiments/run_sqnr.py              # writes results/<stamp>-sqnr/
python experiments/run_feature_dither.py    # writes results/<stamp>-feature-dither/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
