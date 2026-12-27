# LAB A — Instructor Key

Open only after submitting the lab report. No planted bug in this lab. All numbers are from
the reference run. They describe parameter models of the libraries, not the libraries.

## Aliases

Without a filter every peak is at the predicted frequency. Integer ratios keep the alias at
0.0 dB with nothing else in the spectrum. Fractional ratios show the predicted peak plus lines from
timing jitter, because the nearest input sample is up to half a sample away:

| No filter | Predicted and measured peak | Its level | Largest other line |
|---|---|---|---|
| 12 kHz, 48 -> 16 | 4,000 Hz | 0.0 dB | -122.9 dB |
| 9 kHz, 22.05 -> 16 | 7,000 Hz | -2.4 dB | -7.3 dB |
| 30 kHz, 96 -> 44.1 | 14,100 Hz | -1.6 dB | -8.4 dB |

§06 says "slice to 44.1 kHz". 96,000 / 44,100 = 320 / 147, so a slice does not exist. The lab
uses the nearest sample.

## Response, 44.1 -> 16 kHz (the other source rates agree within 0.3 dB at these points)

| Preset | Cutoff | -1 dB | -6 dB | Mean 7.3-7.9 kHz | 8.5 kHz folds at | 10.5 kHz folds at |
|---|---|---|---|---|---|---|
| torchaudio hann | 7,920 | 6,683 | 7,916 | -4.2 dB | -10.8 dB | -44.1 dB |
| torchaudio kaiser | 7,920 | 5,936 | 7,914 | -4.8 dB | -8.9 dB | -25.6 dB |
| kaiser_best | 7,339 | 7,124 | 7,333 | -33.9 dB | -134.3 dB | -141.3 dB |
| kaiser_fast (estimated beta) | 6,946 | 6,601 | 6,941 | -55.3 dB | -113.4 dB | -106.8 dB |
| swr | 7,760 | 7,192 | 7,757 | -4.4 dB | -25.9 dB | -96.5 dB |

**Hypothesis: held in the models.** Tones land where predicted. The torchaudio-hann preset keeps
about 30 dB more of the 7.3-7.9 kHz band than kaiser_best. The size follows from the two
roll-off values, so it is a consequence of the parameters. What the hypothesis does not say:

- The cutoff formula predicts the -6 dB point within 6 Hz. It does not predict where loss
  begins. With only 6 zero crossings, torchaudio-hann is already 1 dB down at 6,683 Hz,
  below kaiser_best's 7,124 Hz. "Higher cutoff" is not "flatter band".
- Keeping more of the top band costs aliasing. An 8.5 kHz tone folds to 7.5 kHz only 10.8 dB down.
- `taps` in the plan counts the span over all phases. Most entries are zero for one phase.

## Break answers

- Twice, at 7.5 kHz: 48-16 gives -3.67 dB and 48-44.1-16 gives -3.66 dB. The extra filter acts
  near 0.99 x 22,050 = 21,830 Hz, far above the band. Loss stacks only if two filters share an
  edge: 48-16-44.1-16 has three filters at 7,920 Hz and gives -9.45 dB (and -12.93 dB at 7.9 kHz).
  So the Lesson 1.3 break case "48 -> 44.1 -> 16 kHz, so two transition bands stack" is not what is
  measured in the 0-8 kHz band.
- Downmix of a left-only tone: -6.02 dB for s16 and -3.01 dB for float output.
- Speech-like clips against torchaudio hann: largest sample difference 224 LSB (swr) to 998 LSB
  (kaiser_fast); RMS difference -42.7 to -31.1 dB. Bit equality is the wrong acceptance test
  between two libraries, and "no difference" is a wrong claim.
- Power above 4.5 kHz relative to the total: native -12.1 dB, upsampled -44.5 dB. The remainder is
  not recovered speech. It is the image of content below 4 kHz that the short filter leaves.

Run time printed by the experiment is this NumPy code on one CPU. Do not grade it.
