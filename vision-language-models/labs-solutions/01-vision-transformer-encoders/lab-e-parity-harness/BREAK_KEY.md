# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference run (24 uploads; `rho` is the mean over the images that changed, at the stage where the fault enters)

| Fault | Stage | Named correctly | rho | Lowest pooled cosine, toy-clip / toy-siglip (BF16) |
|---|---|---|---|---|
| EXIF ignored | pixels | 4 of 4 | 0.99 | 0.204 / 0.262 |
| tRNS ignored | pixels | 4 of 4 | 0.92 | 0.915 / 0.736 |
| BGR | pixels | 20 of 20 | 0.41 | 0.395 / 0.260 |
| crop shifted 1 px | geometry | 16 of 16 / no image | 0.79 | 0.847 / 1.000 |
| torch resize | geometry | 24 of 24 | 0.09 | 0.9999 / 0.9999 |
| no antialias | geometry | 24 of 24 | 0.56-0.57 | 0.994 / 0.909 |
| squash and crop swapped | geometry | 16 of 16 | 0.86 | 0.519 / 0.600 |
| normalized twice | normalized | 24 of 24 | 1.00 / 0.70 | 0.576 / 0.268 |
| no /255 | normalized | 24 of 24 | 1.00 | -0.353 / -0.131 |
| other constants | normalized | 24 of 24 | 1.00 | 0.887 / 0.142 |
| transposed positions | tokens | 24 of 24 | 0.84-0.85 | -0.055 / 0.300 |

Missing images are bit-identical under that fault: gray scans under BGR, square images under a crop shift or a
policy swap, and everything in `toy-siglip` under a crop shift, because squash has no crop.

| Rounding faults | FP32: rho / delta_max / steps | BF16: rho / delta_max / steps |
|---|---|---|
| other operation order, toy-clip | 0.89 / 4.8e-7 / 889 | no difference |
| other operation order, toy-siglip | 0.26 / 1.2e-7 / 128 | 0.015 / 3.1e-5 / **1** (7 of 24 images) |
| arithmetic in BF16, toy-clip | no difference | 0.73 / 0.023 / 240 |
| arithmetic in BF16, toy-siglip | no difference | 0.55 / 0.0039 / 127 |

**Hypothesis: held in part.**

- *The harness names the first divergent stage for every injected fault*: held, on every image that the fault changes.
- *An operation-order change gives a small rho at one BF16 step*: held for a reordering in FP32 followed by a cast. It
  **failed** when the arithmetic itself runs in BF16: more than half of the elements differ, by up to 240 steps. The
  mean subtraction cancels leading digits, so an early rounding error becomes large relative to a small result.
- *A geometry change gives rho near 1*: **failed as a rule.** A 1 px shift gives 0.76 to 0.87 on photos, 0.57 to 0.81 on gray scans, and
  0.00 on square logos. Another resize backend gives 0.09. Flat regions do not change when they move.
  Use the first divergent stage to name geometry faults. `rho` alone cannot do it: BGR (0.41) and a missing filter
  (0.56) overlap with BF16 arithmetic (0.55).

## The one gray level

In `toy-siglip`, only level 127 changes in BF16 under the other operation order, by one step. So `rho` is the share of
pixels at level 127: at most 2.7% here, and zero for 17 images. If all 256 levels were equally common, it would be
1/256 = 0.39%. The report quoted in Lesson 1.7 has 96 of 24,576, which is also exactly 1/256. That is a hint about a
possible mechanism and no proof: its constants and code path were not reproduced here.

## Limits, as declared before the run

They were not adjusted. Two of them turned out badly, and that is part of the lesson.

- `rho` at most 0.01 in BF16 rejects the harmless reordering for 5 images of `toy-siglip`. The share depends on image content, so
  a limit on steps is safer than a limit on `rho`.
- 64 steps in FP32 rejects the reordering for 16 images (toy-clip) and 7 images (toy-siglip), although the largest
  difference is 4.8e-7 and the cosine is 1.0000. Steps are counted at the gold value, and gold values near zero have tiny steps. For the
  normalized stage, an absolute limit is better, for example one BF16 step at 1.0 (0.0078).
- With that absolute limit, BF16 arithmetic still fails for toy-clip (0.023) and would pass for toy-siglip (0.0039).

A new limit must be tested on new images. Choosing it from this table is the mistake that Lesson 1.7 names.

## Breaks

- Parity in FP32 only: "arithmetic in serving dtype" is bit-identical to the reference and passes. In BF16 it fails on all 24 images.
  Its effect on the toy's log-probabilities is small (mean 0.03 and 0.02).
- Easy set without EXIF and `tRNS`: both faults pass with 0 failures, in both dtypes. `missing_features` prints `['exif', 'trns']`.
  Run it before the gate. A pass on a set with gaps is not a pass.
- The transposed position table is not a preprocessing fault, and no stage limit covers it. Only the cosine catches it, for 23 of 24 images.
  One gray scan keeps a pooled cosine of 0.9998 (toy-clip) or 0.9992 (toy-siglip in BF16) while its patch cosine is 0.80 or 0.97.
- Resize backend: the strict rule rejects it and the cosine is 1.0000. Either answer is acceptable if the rule was written
  before the test and names its own limit, for example torchvision's bounds from Lab A.
