# LAB E — Instructor Key

Open only after submitting the lab report. This lab has no planted bug.

## Hypothesis

- **"Half the hop roughly quadruples self-attention time at 30 s": held.** 3,000 positions
  took 43.4 ms and 1,500 took 11.1 ms: a ratio of 3.90 (one layer, width 128, one CPU
  thread, one run; expect other times). The prediction is about the attention matrix. The
  linear projections grow only linearly, so small sizes sit above the quadratic line (188 positions: 0.03
  measured, 0.02 predicted). Whole-encoder time would grow by less than 4.
- **"An unadjusted LB policy on a 20 ms hop masks twice the duration": held**, as arithmetic
  requires: longest mask 2.00 s against 1.00 s, mean 1.00 s against 0.50 s in a 10 s clip.

## Reference results

| Hop / stride | Positions in 30 s | Measured ratio | Predicted |
|---|---|---|---|
| 80 / 2 | 3,000 | 3.90 | 4.00 |
| 160 / 2 and 80 / 4 | 1,500 | 1 | 1 |
| 320 / 2, 160 / 4 and 80 / 8 | 750 | 0.25 | 0.25 |
| 160 / 8 and 320 / 4 | 375 | 0.07 | 0.06 |

Hop and stride trade off exactly in positions, but not in feature content or in the cost
of the stem, which this lab does not measure.

| LB in a 10 s clip | F / T | Longest | Mean time | Channels |
|---|---|---|---|---|
| hop 160, 80 bins | 27 / 100 | 1.00 s | 0.50 s | 16.8% |
| hop 320, 128 bins, copied | 27 / 100 | 2.00 s | 1.01 s | 10.4% |
| hop 320, 128 bins, re-derived | 43 / 50 | 1.00 s | 0.50 s | 16.5% |

The copied policy is wrong in both directions at once: twice the time and about 60% of the
channels. `p` is a share of the utterance, so a hop change leaves it alone.

## Zero fill against mean fill (40 clips, toy recognizer trained without masks)

| Scene | Feature mean | No mask | Mean fill | Zero fill | Zero minus mean |
|---|---|---|---|---|---|
| noisy room | +0.31 | 1.6% | 33.8% | 77.5% | +43.8 [30.9, 57.5] |
| quiet room | -0.49 | 0.0% | 69.4% | 70.3% | +0.9 [-8.1, +10.3] |
| loud (outside the training levels) | +1.05 | 12.8% | 43.8% | 101.2% | +57.5 [42.2, 74.1] |

Zero is not neutral under (x + 4) / 4: it stands for a log10 energy of -4. In the noisy
room that is well below the background, so the mask is a hole that never occurs in
training. In the quiet room zero lies between background and words, and the mean is just
as far from both. So "the mean is the safe fill" is not a law either: it was neutral in the
paper because the features had zero mean. A learner who reports only the noisy room has
half of the answer.

These numbers show how strong each perturbation is. They do not show which fill trains a
better model.

BREAK 2: 3 s is 300 frames, p gives 60, T is 70. The share decides, so the mask is at most 60 frames.

## Mutations the tests catch

Exclusive upper end of the width, starts that let a mask run past the end, overlap counted
twice, T scaled the wrong way, positions rounded down, mean recomputed after each mask.
