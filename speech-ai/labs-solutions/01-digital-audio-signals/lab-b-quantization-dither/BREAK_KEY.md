# LAB B — Instructor Key

Open only after submitting the lab report. No planted bug in this lab. Numbers are from the
reference run on synthetic audio with a teaching extractor.

## Hypothesis 1: SQNR within 0.5 dB of the formula. Fails at 8 bits for amplitude exactly 1.

| Bits | Gap at amplitude 1 | Saturated samples | Gap at amplitude 1 - q |
|---|---|---|---|
| 8 | **-0.81 dB** | 2.81 % | +0.02 dB |
| 12 | -0.21 dB | 0.70 % | +0.02 dB |
| 16 | -0.03 dB | 0.18 % | -0.02 dB |

Signed PCM has no code for +1. The positive peaks saturate, and there the error is up to a full
step instead of half a step. The formula assumes a uniform error on [-q/2, q/2], so it does
not count this. With one step of headroom the hypothesis holds at all three depths.
A report that says "holds" must state which amplitude was used.

## Error spectrum, 16 bits, 997 Hz

| Peak level | Dither | Error, dBFS (model) | Flatness | Third harmonic, relative to the error |
|---|---|---|---|---|
| 0 | none | -101.09 (-101.10) | 0.981 | -46.4 dB |
| -60 | none | -100.96 (-101.10) | 0.548 | -23.0 dB |
| -80 | none | -101.81 (-101.10) | 0.119 | -13.8 dB |
| -80 | RPDF | -98.30 (-98.09) | 0.999 | -48.1 dB |
| -80 | TPDF | -96.32 (-96.33) | 0.999 | -46.9 dB |
| -90 | RPDF | -99.15 (-98.09) | 0.999 | -45.3 dB |
| -100 | none | -103.01 | 0.000 | the output is all zeros |

- Total error power is a poor alarm. At -80 dBFS it is within 1 dB of the model while flatness has
  collapsed. The error is distortion, not noise.
- TPDF costs 4.77 dB and stays on the model at every level. RPDF is flat too, but its power still
  depends on the signal (1.06 dB low at -90 dBFS).

## Hypothesis 2: dither matters mainly in near-silent frames. Holds in direction, with two limits.

Mean L2 distance over 24 mel bins, dither on against off:

| Frame RMS, dBFS | float, 1/32768 | int16, 1.0 | float, 1.0 |
|---|---|---|---|
| below -100 | 11.9 | 97.4 | 107.3 |
| -100 to -90 | 6.0 | 8.4 | 102.0 |
| -80 to -70 | 0.77 | 1.69 | 85.4 |
| -70 to -60 | **1.49** | **2.55** | 80.6 |
| -30 to -10 | 0.03 | 0.03 | 40.9 |

1. The distance does not fall steadily with level. A -65 dBFS voiced frame has nearly empty mel
   bins above its formants, and dither fills them. The room-noise frames in the -80 to -70 bin have no
   empty bins. Frame RMS alone does not say where dither matters.
2. The first two columns have the same noise in dBFS. They differ because of the floor. On the
   float scale 2,814 of 5,140 frames have a floored bin with dither off, and 2,807 with it on. On the
   int16 scale the counts are 237 and 0. The fixed floor hides quiet content on the float scale.
   So porting the dither constant is not enough: the floor is also a constant with a scale.

## Break answers

- `dither=1.0` is -90.31 dBFS on int16-valued input and 0 dBFS on float input. On floats the
  correlation with the undithered features falls from 0.993 (dither 1/32768) to 0.316, and every
  level bin moves, including the loudest.
- Where nothing is floored, int16 features minus float features is 20.7944 = 2 ln 32768 exactly.
- A useful guard: compute 20 log10(dither / full scale) and refuse anything above about -80 dBFS.
- `FLOOR = 0`: digital-silence frames give log(0) = -inf (NumPy warns, nothing raises).
