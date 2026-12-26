# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug file.

## Reference results: `run_mixtures.py` (20 paired seeds, 120,000 tokens)

Change from real-only, with a 95% interval. Shares are by tokens.

| unique real | judge, round | share | mean | rare slice |
|---|---|---|---|---|
| 40 (mean 0.815, rare 0.529) | independent, 1 | 0.6 | +0.023 +- 0.011 | +0.009 +- 0.026 |
| 40 | correlated, 1 | 0.6 | +0.014 +- 0.010 | -0.001 +- 0.028 |
| 40 | correlated, 3 | 0.6 | +0.011 +- 0.008 | -0.004 +- 0.021 |
| 400 (mean 0.856, rare 0.757) | independent, 1 | 0.1 | -0.000 +- 0.001 | -0.017 +- 0.018 |
| 400 | independent, 1 | 0.6 | -0.006 +- 0.003 | -0.107 +- 0.045 |
| 400 | independent, 3 | 0.6 | -0.009 +- 0.003 | -0.131 +- 0.053 |
| 400 | correlated, 1 | 0.6 | -0.014 +- 0.002 | -0.194 +- 0.045 |

- Workload dependence is clear. With 40 unique records the real part is repeated many times,
  and synthetic records raise the mean. With 400 they replace useful real records, and both
  numbers fall.
- **No sign reversal in the default run.** Where the mean rises, the rare slice does not move
  clearly. Where the rare slice falls, the mean falls too, by much less: at 400 records and a
  60% share the slice loses 11 to 19 points while the mean loses about 1 point.
- At intermediate sizes a weak reversal appears. With 100 unique records, independent judge,
  round 1, 30% share: mean +0.003 +- 0.002, rare -0.016 +- 0.015. This is one cell out of
  many, with an interval that almost touches zero. Treat it as a lead, not as a finding.
- Judges: in round 1 the independent judge rejects 0.21 to 0.22 and leaves 99% correct labels.
  The correlated judge rejects 0.16 to 0.17 and leaves 93 to 95%. In round 3 the correlated judge
  rejects 0.01. That is agreement with itself, although its labels are still 96 to 98% correct,
  because the narrowed generator has stopped producing hard cases.
- The independent judge does not protect the rare slice either. It fixes labels, not coverage.
  In round 3 only 0.03 to 0.08 of rare anchor points have a synthetic neighbour.
- The generator has one Gaussian per class, so it cannot represent the rare mode. That it loses
  the mode is an assumption of the toy. How much this costs is a result.

## Reference results: `run_acquisition.py` (20 paired seeds)

Holdout accuracy at 200 annotation minutes; difference from random with a 95% interval.

| workload | random | uncertain | diverse |
|---|---|---|---|
| clean pool | 0.832 | -0.003 +- 0.007 | +0.001 +- 0.007 |
| junk in the pool | 0.826 | +0.003 +- 0.011 | +0.006 +- 0.009 |
| bad start | 0.824 | +0.001 +- 0.006 | +0.008 +- 0.009 |
| holdout shifted to rare | 0.753 | -0.014 +- 0.021 | -0.002 +- 0.020 |

- **No policy differs clearly from random**, at equal minutes or at equal money. Random labels
  about 165 items for the price of about 100 uncertain ones, and that cancels the better
  choice of items.
- This is not proof of no effect. The intervals allow differences of about 1 point (2 to 3 and
  more on the shifted holdout).
- Accuracy on the queried batch is 0.41 to 0.54 for uncertain batches while holdout accuracy is
  about 0.83 (0.74 on the shifted holdout). The queue is selection-biased and cannot serve as a
  test set.
- Uncertain batches send more items to escalation than random ones (25 against 16 on the clean
  pool), from fewer items.

**Hypothesis:** partly supported. Mixture gains depended on the workload. Query-policy gains
were not detected at all, so nothing can be said about their workload dependence. The predicted
reversal of an aggregate gain did not appear in the default run.

## Expected answers

- A weak rater disagrees with the others on easy items. An ambiguous guide makes all raters
  disagree with each other on the same items.
- A generator rollback removes every synthetic record of that revision and all descendants,
  including later rounds and any later real/synthetic mixture. It does not change trained weights.
