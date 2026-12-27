# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the learner breaks
the head list and the audio. Attention maps and CTC posteriors are generated with invented
sizes, so no number here describes a real checkpoint.

## Reference results (24 clips, 576 words, share of word starts within the tolerance)

| Method, slice | n | 20 ms | 50 ms | 100 ms | 200 ms | Median error |
|---|---|---|---|---|---|---|
| DTW, all | 576 | 0.35 | 0.75 | 0.85 | 0.85 | -20 ms |
| DTW, middle word, no pause before | 469 | 0.41 | 0.88 | 1.00 | 1.00 | -13 ms |
| DTW, after a pause of 0.5 s or more | 62 | 0.00 | 0.00 | 0.00 | 0.02 | -513 ms |
| DTW, first word | 24 | 0.00 | 0.00 | 0.00 | 0.04 | -347 ms |
| DTW, last word | 24 | 0.46 | 0.83 | 0.88 | 0.88 | -3 ms |
| forced alignment, all | 576 | 0.22 | 0.88 | 1.00 | 1.00 | +32 ms |
| forced alignment, after a pause | 62 | 0.19 | 0.87 | 1.00 | 1.00 | +35 ms |

**Hypothesis: partly supported.**

- *50 ms is much lower than 200 ms*: 0.75 against 0.85 for DTW. The gap is 10 points, and it
  is the smaller problem. The words that fail at 200 ms fail at every tolerance.
- *Errors cluster after pauses*: strongly, for DTW only. 61 of 62 words after a pause miss
  even 200 ms.
- *Errors cluster at window boundaries*: only for the first word, and that is the pause
  effect again (silence before speech). The last word is not worse than others. The toy has
  no words cut by the border, so the spec's claim about borders is not fully tested.

## Why a pause gives an early start

DTW gives every position to some token. In a pause no token has a bump, so normalization
across tokens turns the noise floor into values of normal size, and the path crosses from
one word to the next wherever this noise is cheapest. The following word then starts inside
the pause: always too early, by any amount up to the pause length. Forced alignment has a
blank state that owns the silence. The same reason explains the first word: the prefix row
has no evidence for the silence that it should own.

Inserted pause, same sentence, error of the next word (10 / 50 / 90%):

| Method | No pause | 2 s pause |
|---|---|---|
| DTW | -35 / -7 / +41 ms | -1618 / -749 / -445 ms |
| forced alignment | +7 / +27 / +52 ms | +13 / +40 / +55 ms |

For redaction, an early start silences too much, which is safe for that name. But the end of
the word *before* the pause is wrong too if you take it from the next word's start, so check
both sides.

DTW is better at 20 ms and forced alignment at 50 ms. This order follows from the assumed
CTC delay of about 30 ms and the assumed head lags. Do not carry it over to real models.

## Median filter

| Width | 20 ms | 50 ms | 200 ms |
|---|---|---|---|
| 1 | 0.352 | 0.757 | 0.856 |
| 7 | 0.354 | 0.750 | 0.854 |
| 15 | 0.372 | 0.757 | 0.854 |
| 31 | 0.253 | 0.630 | 0.854 |

At 200 ms the width looks irrelevant. At 50 ms, 31 positions (0.62 s, longer than a word)
costs 12 points. Tune at the tolerance you need. No width repairs the pauses.

## Wrong heads

| Tuned checkpoint | 50 ms | 200 ms |
|---|---|---|
| base head list | 0.39 | 0.71 |
| heads found on 4 calibration clips | 0.62 | 0.85 |

The base list shares only head (2, 4) with the tuned one. The output is still monotone and
looks plausible, because DTW always returns a path. Nothing raises an error; only the
measurement against reference times shows it. The calibration finds exactly the four
tracking heads. The remaining difference to the base checkpoint (0.62 against 0.75) comes
from the lags that these heads happen to have.
