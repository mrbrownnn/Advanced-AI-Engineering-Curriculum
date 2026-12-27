# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference frontier (toy RVQ, K = 256, Q = 8, 100 frames/s, 24 held-out utterances each)

Codec fitted to all three content types:

| Content | RMSE dB, 1 / 4 / 8 levels | Entropy bits by level (of 8) | Saturation, 0.5 dB | Saturation, 20% |
|---|---|---|---|---|
| clean | 2.25 / 1.09 / 0.71 | 6.08 6.05 6.11 6.24 6.27 6.30 6.30 6.60 | 4 | 7 |
| noisy | 2.55 / 1.78 / 1.21 | 6.18 6.60 7.04 7.44 7.58 7.57 7.63 7.63 | 5 | 7 |
| music | 5.84 / 3.69 / 2.67 | 5.81 7.16 7.38 7.46 7.54 7.65 7.66 7.68 | 6 | 6 |

| Content | Nominal | Entropy, pooled | Adaptive, pooled | Adaptive, one utterance at a time | Tokens/s |
|---|---|---|---|---|---|
| clean | 6,400 | 4,995 | 5,124 | 5,113 | 800 |
| noisy | 6,400 | 5,767 | 5,893 | 6,029 | 800 |
| music | 6,400 | 5,836 | 5,960 | 5,471 | 800 |

## Hypothesis

- **Entropy below log2 K at every level: held.** It is nearly certain in advance: only
  perfectly equal frequencies reach 8 bits. The size of the gap is the finding.
- **Most for late levels: did not hold. The order is reversed.** The largest gap is at an
  early level. Early levels see structure, which is far from uniform. Late residuals look
  like noise, and k-means spreads noise evenly. A real codec may differ: measure it.
- **Clean speech saturates earlier than music: depends on the definition.** With 0.5 dB, 4
  against 6 levels. With 20% of the final error, 7 against 6. Music simply has larger errors,
  so an absolute tolerance favours clean speech. Accept either answer if the tolerance was
  fixed in section 1.

## Sample size

| Frames | Level 1 | Level 8 | Uniform reference |
|---|---|---|---|
| 200 | 3.53 | 5.94 | 6.98 |
| 1,000 | 5.82 | 6.54 | 7.80 |
| 4,800 | 6.08 | 6.60 | 7.96 |

With one 2 s utterance, about 1 bit of the "gap" at any level is only the small sample. With
K = 1024 it would be 2.5 bits. Level 1 at 200 frames is also low because one utterance
covers few sounds of one speaker.

The adaptive coder pays to learn its table. Over a pooled stream that costs about 2%. On
separate utterances it can cost less than pooling (music), since each utterance uses few codes.

## Breaks

- **Codec fitted to clean speech only.** Noise gives 0.04 to 3.6 bits per level and an error of
  7.5 to 12.4 dB. The entropy rate falls to 1,787 bps because nearly all frames land on
  a few codes. Low entropy here means a codec that fails, not one that compresses well.
- **Decoding with fewer levels.** Without dropout, one level gives 5.70 dB, and 5.63 dB with
  p = 0.5. The largest seed spread is 0.31 dB. **The break did not break.** Greedy RVQ with a
  commitment loss on every level already orders the levels, and this small decoder is
  smooth, so a truncated sum is a slightly blurred input, not a foreign one. A deep decoder
  with adversarial losses has more ways to fail.
- **Cost of dropout at the full rate:** 3.98 (p = 0), 4.18 (p = 0.5), 4.43 dB (p = 1). The
  direction agrees with DAC's report that dropout on every example hurts the full rate.
  Share of examples at the full rate: 1.00, 0.56, 0.12. The formula gives 1, 0.5625, 0.125.

The team in section 7 is wrong: entropy coding changes bits on the wire. The model still
predicts 800 indices per second.
