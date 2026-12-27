# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug file. Planted bugs are in labs A and E.

All error rates are from a toy encoder on a synthetic language. They say nothing about wav2vec 2.0.

## Reference results: token error rate

Difference: policy minus standard. Interval: 95% over 100 test utterances, edits averaged over three seeds.

| Policy | 8 utterances: mean, difference | Seeds | 48 utterances: mean, difference | Seeds |
|---|---|---|---|---|
| standard | 0.728 | | 0.474 | |
| no head-only phase | 0.698, -0.030 [-0.055, -0.002] | -0.090, +0.035, -0.034 | 0.466, -0.007 [-0.023, +0.009] | +0.002, -0.028, +0.004 |
| top-2 re-initialized | 0.706, -0.022 [-0.048, +0.004] | +0.018, +0.018, -0.100 | 0.477, +0.004 [-0.012, +0.019] | -0.004, +0.016, -0.001 |
| mask_time_prob 0.65 | 0.657, -0.071 [-0.100, -0.043] | -0.125, -0.040, -0.048 | 0.578, +0.104 [+0.087, +0.121] | +0.074, +0.170, +0.068 |
| front unfrozen | 0.711, -0.017 [-0.033, -0.002] | -0.011, -0.020, -0.020 | 0.449, -0.024 [-0.035, -0.014] | -0.015, -0.027, -0.031 |

## Hypothesis: not supported

- **Re-initialization helps more at the small budget: not shown.** The interval contains 0 at both
  budgets, so the §06 falsifier fires. The mean gain at 8 utterances comes from one seed (-0.100);
  the other two are slightly worse. This does not contradict the published table in Lesson 3.6: that is a
  12-layer model on real speech, with the number of kept layers chosen on a dev set.
- **`mask_time_prob = 0.65` hurts both: false in the toy.** It masks 48% of the frames. It hurts at 48
  utterances (all seeds) and helps at 8 (all seeds). A likely reason: with 8 utterances and 100 steps the
  model sees each utterance about 75 times, and heavy masking acts as regularization. At 48
  utterances the same steps give each about 12 visits, so the harder task mostly slows learning.
  The run does not prove this. A longer run at 48, or a sweep of the probability, would test it.
- **Unfreezing the front helps in the toy**, by a small amount at both budgets. The toy front is one small
  convolution, with no normalization over padded batches and little to break. Do not carry this to a real encoder.

## Bootstrap against seeds

"No head-only phase" at 8 utterances: the interval excludes 0, but one seed of three has the opposite
sign. The interval resamples test utterances. It treats the three label subsets and
initializations as fixed. The claim "this policy is better at this budget" needs more subsets.

## Missing mask vector (simulated fault)

| Loading | `mask_time_prob` | Report | Run |
|---|---|---|---|
| old | 0 | min -2e35, max 3e35, NaN 1 | trains normally, last loss 0.83: the fault is invisible |
| old | 0.05 | same | loss not finite at step 0 |
| fixed | 0 | 0.02 to 0.95, NaN 0 | last loss 0.83 |
| fixed | 0.05 | same | last loss 1.19 |

The vector is used only when masking is on. A checkpoint can therefore pass an inference test and fail in
the first training step. Real leftover memory can also hold small, harmless-looking values, so
the check must stop on the missing key itself, not only on strange numbers.

## Limits a good report names

One pre-trained encoder, one learning rate and step count for all policies, no dev set, greedy
decoding, and an error rate near 0.7 at the small budget, where no policy gives a usable system.
