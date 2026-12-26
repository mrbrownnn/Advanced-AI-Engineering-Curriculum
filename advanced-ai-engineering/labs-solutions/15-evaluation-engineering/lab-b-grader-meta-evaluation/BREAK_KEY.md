# LAB B key (instructor)

No planted-bug file in this lab.

## Observed reference results (SIMULATED judges and raters)

`experiments/run_meta_eval.py`, 20 judge configurations, 400 pairs each. Error is the
share of decided verdicts that differ from the adjudicated label, mean over seeds.

| Grader | plain | verbose | cue | ambiguous | kappa |
|---|---:|---:|---:|---:|---:|
| exact | 0.48 | 0.51 | 0.51 | 0.51 | 0.07 |
| semantic | 0.001 | abstains on all | abstains on all | 0.17 | 0.32 |
| judge-small, one order | 0.34 | 0.34 | 0.41 | 0.50 | 0.42 |
| judge-small, balanced | 0.05 | 0.14 | 0.20 | 0.32 | 0.68 |
| judge-large, one order | 0.27 | 0.38 | 0.38 | 0.51 | 0.44 |
| judge-large, balanced | 0.06 | 0.21 | 0.23 | 0.32 | 0.64 |

- Swap consistency: mean 0.49 and 0.51, range 0.27 to 0.85. No configuration reaches 0.90.
- Repeat stability, same order: 0.75 and 0.72. Part of the order "sensitivity" is plain
  noise. A learner who blames all swap disagreement on position is wrong.
- Adjudicated labels differ from the hidden truth on 4.5% of pairs.
- Cost per pair: about 0.002 and 0.021 (judges, two orders, one retry) against 1.09
  (raters). The units are invented.
- Pass-rate correction with 100 labels: mean absolute error 0.073 to 0.020 (small) and
  0.075 to 0.018 (large); 95% interval coverage 0.95 and 1.00 over only 20 seeds.
- The costlier judge is not better on every slice.
- Policy: the rule checker is "auto" on `plain` only. No judge slice is "auto".

The hypothesis **held** (stress slices clearly worse than `plain`, one-order verdicts,
in 8/20 configurations for the small judge and 14/20 for the large). Be careful: the
simulation builds order, length and cue biases in, with random sizes. That biases are
*detectable* is therefore close to an assumption. What the learner can show is how large
a sample and which measurement detect them, and that 12 of 20 small-judge
configurations do not show a clear slice difference at this sample size.

## Expected answers

- Exact match fails on valid equivalents, so it is wrong on about half of the pairs.
- The cue prefix and the padding make the rule checker abstain: coverage failure, not
  error. Those pairs still need a decision (dual grade or expert).
- Skipping the identity mapping makes a position-biased judge look consistent.
- Calibration labels from `plain` only miss the length and cue bias: the corrected
  estimate stays biased and its interval is falsely narrow.

## Observed: calibration labels from `plain` only

Same 20 seeds, 100 labels taken only from `plain` answers. Mean signed error of the
corrected pass rate is +0.043 (small) and +0.049 (large), against about 0.00 with a
random sample. 95% interval coverage falls to 0.55, and the interval is narrower
(about 0.08 wide against 0.12). Not part of `run_meta_eval.py`; the learner writes it.
