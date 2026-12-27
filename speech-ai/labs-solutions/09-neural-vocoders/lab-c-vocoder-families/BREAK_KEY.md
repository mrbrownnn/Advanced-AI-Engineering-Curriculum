# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug. All numbers come from toy regression
vocoders on synthetic audio (6 held-out speakers, 3 styles, 0.6 s clips) and describe only those.

## Mismatched minus matched (paired, 95% interval over speakers)

| Contract, head | floor | f_max | scale | norm | power |
|---|---|---|---|---|---|
| HiFi-GAN fields, time-domain: spectral | 0.00 | +0.49 | +0.17 | +7.54 | +0.69 |
| HiFi-GAN fields, Fourier: spectral | 0.00 | +0.37 | +0.09 | +5.07 | +0.80 |
| Vocos-style, time-domain: spectral | 0.00 | +0.04 [-0.02, +0.09] | **-0.11 [-0.19, -0.05]** | +1.81 | +0.64 |
| Vocos-style, Fourier: spectral | 0.00 | +0.08 | +0.06 | +2.07 | +0.82 |
| HiFi-GAN fields, time-domain: log-f0 RMSE | 0.00 | +0.03 | +0.26 | +1.03 | +0.40 |
| HiFi-GAN fields, Fourier: voicing error | 0.00 | +0.03 | +0.09 | +0.33 | **-0.30** |
| Vocos-style, Fourier: voicing error | 0.00 | +0.13 | +0.23 | +0.28 | **-0.31** |

**First half of the hypothesis, "matched beats mismatched on every proxy": failed.**

- The power mismatch *lowers* the Fourier head's voicing error by about 0.3 while every spectral
  measure gets worse. A likely reason: doubled log values stretch spectral peaks, so the output is
  more periodic. The metric improves and the sound is wrong.
- The scale mismatch gives the Vocos-style time-domain head a slightly *smaller* spectral distance,
  while its log-f0 RMSE rises by 0.18. The cause was not isolated. The matched distance of this toy
  head is already large (about 1.2 nats), so errors can cancel.
- The floor mismatch leaves the HiFi-GAN-fields models unchanged. For the Vocos-style models it
  moves only mel L1 (+0.17 and +0.19): the ruler with the 1e-7 floor sees the pauses, the spectral
  distance clips them.

**Second half, "f_max and scale/norm degrade more than floor": held on log-f0 RMSE in every cell where
it is defined, and on the spectral distance except in the Vocos-style time-domain head**, where
scale is better than matched and the f_max interval includes zero. On mel L1 it fails for the
Vocos-style models: floor (+0.17, +0.19) is as large as f_max (+0.17, +0.15).

## BREAK: singing

Fourier minus time-domain log-f0 RMSE on singing: -0.12 [-0.20, -0.04] with HiFi-GAN fields and
-0.07 [-0.21, -0.00] with Vocos-style fields. **The predicted direction did not appear in this toy.**

- The time-domain head depends on a *predicted* f0. Singing lies outside its training range, so f0
  is wrong (RMSE 0.38 and 0.36). The Fourier head never uses f0: its pitch sits in the magnitude.
- The phase weakness shows up elsewhere. The Fourier head's voicing error is 0.32 to 0.54 on
  matched mels, against 0.03 to 0.05 for the time-domain head on read and expressive speech.
- log-f0 RMSE counts only frames voiced in both tracks. It covers 15 and 10 of 18 clips for the
  matched Fourier head, and 0 of 18 under the norm mismatch, where the worst condition reports no
  pitch error at all. Always report coverage beside it.

This follows from how the two heads are built. It says nothing about which released model sings
better. It does show that the spec's falsifier needs the voicing error next to log-f0 RMSE.

## Other expected answers

- Tracker error on the originals: log-f0 RMSE at most 0.002, voicing error 0.02 to 0.03.
- The feature-matching weight 2 is inside `models.py::feature_loss` (`return loss*2`). Budgets of
  the worked example: 24.0 with a 75% mel share, and 12.0 with 50%.
- "HiFi-GAN" and "Vocos" in the row labels name mel fields, not models.
