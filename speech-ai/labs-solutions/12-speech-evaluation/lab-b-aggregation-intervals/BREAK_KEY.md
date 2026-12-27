# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All error counts are simulated.

## Planted bug

`starter/bugged_cluster.py` draws speakers with replacement and then selects rows with
`np.isin(speaker, drawn)`. A speaker who was drawn three times enters once. The replicate is
a random subset of about 63% of the speakers, not a resample of the full size. A subset
drawn without repetition varies less, so the interval is too narrow.

Exposing measurements:

- Mean words per replicate / words in the data: **0.637**, where a resample must give 1.0.
- In the test's design (24 speakers, equal lengths), a replicate uses 850 words where every
  resample must have 1,200.

| 40 speakers x ~20 utterances, 200 sets, 300 replicates | bugged | fixed |
|---|---|---|
| speaker_sd 0.3: mean width / coverage | 0.0157 / 0.850 | 0.0202 / 0.950 |
| speaker_sd 0.8: mean width / coverage | 0.0367 / 0.840 | 0.0483 / 0.910 |

Fix: concatenate the rows of every drawn speaker, with repeats, or use integer weights.

## Hypothesis: held when speakers differ, falsified when they do not

"The speaker interval is wider than the utterance interval", 200 simulated test sets per cell:

| speaker_sd | speakers x utterances | Width ratio | Wider in | Coverage utterance / speaker |
|---|---|---|---|---|
| 0 | 8 x ~20 | 0.88 | 29% | 0.960 / 0.890 |
| 0 | 40 x ~4 | 0.97 | 40% | 0.940 / 0.935 |
| 0 | 40 x ~20 | 0.98 | 43% | 0.960 / 0.955 |
| 0.3 | 8 x ~20 | 1.39 | 80% | 0.780 / 0.890 |
| 0.3 | 40 x ~4 | 1.09 | 73% | 0.905 / 0.945 |
| 0.3 | 40 x ~20 | 1.59 | 100% | 0.760 / 0.950 |
| 0.8 | 8 x ~20 | 2.51 | 99% | 0.475 / 0.835 |
| 0.8 | 40 x ~4 | 1.44 | 100% | 0.730 / 0.855 |
| 0.8 | 40 x ~20 | 2.92 | 100% | 0.470 / 0.905 |

- Repeated speakers alone do not make the interval wider. Speakers must also differ. With
  speaker_sd 0 the utterances really are independent, and the ratio is about 1 or below.
- More utterances per speaker make the utterance bootstrap worse, not better: 0.730 falls to
  0.470. The extra utterances shrink an interval that ignores the speaker effect.
- The speaker bootstrap is better, but not perfect. With 8 speakers it covers 0.84 to 0.89.
  Few clusters and a skewed speaker effect both make it too narrow. A bootstrap cannot show
  speakers that the test set does not contain.
- The coverage has a standard error of about 0.015 at 0.95 and about 0.035 at 0.5.

Paired against unpaired: B has a true 10% lower error rate. With speaker_sd 0.8 and 40 x ~20,
the paired interval finds it in 60% of the sets and the unpaired one in 0%; the unpaired
interval is 4.7 times wider. With 40 x ~4 even pairing finds it in only 20%. Pairing does not
replace sample size.

## Rules on one test set (481 utterances, 81 speakers)

| Rule | A | B |
|---|---|---|
| pooled | 0.0515 | 0.0630 |
| utterance mean | 0.0546 | 0.0706 |
| filtered mean (dropped 3 / 9) | 0.0493 | 0.0505 |
| speaker mean | 0.0590 | 0.0819 |
| dataset average | 0.0974 | 0.1201 |

No rule reverses the ranking here. The values still differ by a factor of two, and the filter
removes most of the gap between the systems: 0.0012 instead of 0.0115. Its drop count, 9
against 3, is the evidence of the hallucinations.

One bad speaker (20 utterances, everything wrong for both systems):

- Pooled WER of A goes from 0.0515 to 0.0932, and this speaker owns 47% of A's errors.
- The filtered mean does not move at all. It drops 23 items instead of 3.
- The speaker interval grows from 0.024 to 0.140, the utterance interval from 0.016 to 0.038.
- The paired difference stays at 0.011 [0.001, 0.021]. The speaker fails both systems equally,
  so the difference cancels. The unpaired interval grows from 0.041 to 0.230.

Endpoints depend on how your code draws random numbers. Expect changes in the third decimal.
