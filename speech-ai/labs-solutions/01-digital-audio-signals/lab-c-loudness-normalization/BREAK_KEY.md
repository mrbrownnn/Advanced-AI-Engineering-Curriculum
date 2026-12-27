# LAB C — Instructor Key

Open only after submitting the lab report. No planted bug in this lab. Numbers are from the
reference run on synthetic clips.

## Hypothesis, part by part

**1. Two meters within 0.1 LU at 48 kHz: held here.** The two filter sets differ by at most
0.042 LU at every duration, and by about 0.043 LU for each single sound type. This compares
coefficients inside one meter. It cannot show differences in block counting or
gating between two libraries.

At 16 kHz the designed filters stay within 0.06 LU. The 48 kHz table used at 16 kHz is wrong
by up to 2.17 LU (1 s clips) and by 1.3 to 1.4 LU on longer ones. Its corner frequencies move
down by a factor of three. Nothing raises. A 997 Hz tone or a comparison between rates
reveals it.

**2. Ungated level more than 3 dB lower above half silence: held, but it is arithmetic.**
Gating removes digital silence, so the gap is -10 log10(kept share):

| Silence | Formula | Gated minus ungated K, six clips | Gated minus plain RMS |
|---|---|---|---|
| 25% | 1.25 | 1.08 to 1.29 | 0.97 to 1.60 |
| 50% | 3.01 | 2.90 to 3.11 | 2.73 to 3.36 |
| 60% | 3.98 | 3.89 to 4.10 | 3.70 to 4.33 |
| 75% | 6.02 | 5.97 to 6.18 | 5.74 to 6.38 |

The threshold in the hypothesis is the formula at 50%, so exactly there it can go either way.
Blocks that straddle the speech edge and the K-weighting explain the small spread.

**3. Gain within 6 dB costs less than 1% clipping: not supported on the toy recogniser.**

| Change | SER change, absolute features (clean 0.134) | SER change, mean-normalized (clean 0.072) |
|---|---|---|
| -6 dB | **+0.062** [0.044, 0.083] | 0.000 |
| +6 dB | -0.033 [-0.058, -0.009] | 0.000 |
| clip 1% | 0.000 | -0.005 [-0.017, 0.005] |
| clip 5% | +0.011 [0.003, 0.023] | +0.020 [0.002, 0.040] |
| clip 20% | +0.194 [0.163, 0.228] | +0.353 [0.307, 0.408] |

With absolute features the order is reversed: level costs more than 1% clipping. With
mean-normalized features neither costs anything measurable. Level sensitivity follows
from the feature normalization, which is built in. The transferable point: look at how the
recogniser normalizes its features before you predict what gain does. The question for a real
model stays open.

## Normalization, 40 clips, half with a loud click

| Target | Limiter | Naive gain clips | Actions | Worst true peak | More than 1 LU off target |
|---|---|---|---|---|---|
| -23 | off | 10 | 30 gain, 10 capped | -1.00 dBTP | 10, worst 14.7 LU |
| -23 | on | 10 | 30 gain, 10 limited | -1.00 dBTP | 1, worst 1.3 LU |
| -20 | off | 11 | 28 gain, 12 capped | -1.00 dBTP | 11, worst 17.7 LU |
| -20 | on | 11 | 28 gain, 12 limited | -1.00 dBTP | 1, worst 1.4 LU |

Capping is safe and misses the target. Limiting reaches it and changes the waveform near the
peak. Neither is silent, because the report carries the action.

## Emilia-style step

Inputs at -31.0 and -22.0 LUFS both leave at -14.2 LUFS, with a largest sample difference of 3e-16.
Across the 40 clips the outputs range from -36.7 to -11.3 LUFS. The step is peak
normalization. Calling it loudness normalization is wrong. The only trace of the first step is
saturation, if +3 dB pushes a peak past full scale.

## Common errors

Using all blocks for the relative gate gives a threshold of -35.01 and lets the -35 blocks in. Averaging dB
values instead of energies moves the threshold too. Both pass on clips without pauses.
