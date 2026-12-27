# LAB E — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_batcher.py` builds the attention mask from relative lengths:
`round(samples_i / samples_max * frames_max)`. Frame counts are not proportional to samples,
because of the 400-sample field: N(n) = floor((n - 400) / 320) + 1. With 16,000 of 48,000 samples it keeps
round(149 / 3) = 50 frames, but only 49 are real. Attention then reads one frame that is
partly padding. The returned features are cut with the correct count, so shapes look right.

| Max padding ratio of a bucket | Bugged: worst difference, clips above 1e-4 | Repaired |
|---|---|---|
| 0 | 0, 0 of 32 | 0 |
| 0.1 | 4.9e-2, 4 of 32 | 1.4e-6 |
| 0.3 | 4.0e-2, 5 of 32 | 1.4e-6 |
| 0.7 | 4.0e-2, 5 of 32 | 1.4e-6 |

Shortest route: compare the row sums of the mask with `real_frames(length)`. The clips that
differ are those where the two disagree. The error is one frame at most, so its size does not
grow with the padding ratio. That separates it from the other leaks. Fix: count frames from
each true length. A transcript test would probably miss it: compare features.

## Reference results (24 clips of 1 s, largest feature difference; error rate in brackets)

| Checkpoint, input statistics, mask | Ratio 0 | 0.5 | 0.67 | 0.9 | Single |
|---|---|---|---|---|---|
| group, clip, no mask | 0 (0.072) | 324 (0.515) | 348 (0.474) | 676 (2.258) | 0.072 |
| group, clip, mask | 0 (0.072) | 322 (0.351) | 348 (1.206) | 676 (2.711) | 0.072 |
| group, padded, mask | 0 (0.072) | 355 (1.351) | 455 (2.381) | 629 (2.371) | 0.072 |
| layer, clip, no mask | 0 (0) | 2.6 (0) | 3.2 (0.010) | 5.6 (0.031) | 0 |
| layer, clip, mask | 0 (0) | 1.9e-6 (0) | 1.9e-6 (0) | 1.9e-6 (0) | 0 |
| layer, padded, mask | 0 (0) | 7.8 (0.495) | 9.1 (1.144) | 8.6 (1.485) | 0 |
| layer-raw, none, mask | 0 (0) | 1.9e-6 (0) | 1.9e-6 (0) | 1.9e-6 (0) | 0 |

- **Hypothesis: held in the toy.** Group-norm differences grow with the ratio, and layer norm with a mask
  and clip statistics stays at float error. Do not compare 324 with 2.6 directly: the feature
  scales of the two checkpoints differ. Compare the error rates.
- The error rate is less regular than the feature difference: for group norm without a mask it is lower at
  0.67 than at 0.5. A largest difference and an error rate answer different questions.
- **A mask does not repair group norm.** The statistics are spoiled in the convolution stack, before
  attention. In this run the mask helps at 0.5 and hurts at 0.67 and 0.9. One checkpoint cannot
  support a rule about the direction.
- Layer norm without a mask changes the features by 2.6 to 5.6 and almost no transcripts. The
  leak is real but nearly silent on this easy task.
- Padded input statistics break the layer-norm checkpoint too. The padding is then no longer zero, and
  the real samples are rescaled.

## The wrong `do_normalize` flag, no padding

| Checkpoint | Right flag | Wrong flag |
|---|---|---|
| toy-group | 0.072 | 0.072 |
| toy-layer | 0 | 0.031 |
| toy-layer-raw | 0 | 0 |

`toy-group` starts with a convolution without bias and a group norm over time. Scaling the input scales each
channel, and an offset adds a constant to each channel; the group norm removes both. So the flag
cannot matter there, up to its small epsilon. The other two show that a wrong flag may cost
little on easy data. It is not evidence that the flag is harmless.

## Serving policy a good report reaches

Group norm: batch only equal lengths (`bucket` with ratio 0) or run alone. Layer norm: any bucket,
with clip statistics and a mask counted from true lengths. Re-measure features, not only transcripts.
