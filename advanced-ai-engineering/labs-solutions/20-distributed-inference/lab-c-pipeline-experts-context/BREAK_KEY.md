# LAB C — Instructor Key

Open only after submitting the lab report. This lab has no planted bug. All numbers are simulated.

## Ring and one-shot pipeline

**Hypothesis, cycle part: held.** 42 cells (three stage sets, two hop times, m = 1 to 7) match
max(sum(t + x), m * max t) with a difference of 0 ms. This is expected: with fixed times both are
the same model. It checks the simulator. It is not evidence about a real runtime.

6, 6, 6, 9 ms with 0.5 ms hops: cycle 29, 29, 29, 36, 45 ms for m = 1 to 5, and 111.1 steps/s from m = 4 on.
One-shot prefill with 4 stages of 6 ms: 24, 42 and 114 ms for 1, 4 and 16 batches; utilization 25%, 57%, 84%.
Moving layers freely in the 5, 8, 5 ms pipeline gives 6, 6, 6 ms. At m = 3 and 0.4 ms hops the cycle falls from
24 to max(19.2, 18) = 19.2 ms.

## Mixed work: where the formula fails (three seeds)

| Chunk share | m | Simulated cycle | Formula, mean stage time | Miss | p99 gap |
|---|---|---|---|---|---|
| 0.05 | 1 | 29.5 | 29.5 | 0% | 106 |
| 0.05 | 4 | 39.2 | 29.7 | +32% | 118 |
| 0.20 | 4 | 69.1 | 41.8 | **+65%** | 138 |
| 0.20 | 8 | 97.3 | 81.1 | +20% | 160 |
| 0.50 | 4 | 97.5 | 65.8 | +48% | 146 |
| 0.50 | 8 | 132.1 | 128.9 | +3% | 188 |
| 0 or 1 | 1, 4, 8 | equal | equal | 0% | |

- A slow batch-step holds the batches behind it on every stage. The time they lose is not in the mean.
- With m = 1 nobody is behind. With share 0 or 1 all work is equal. The formula is exact in these cases.
- With many batches a queue in front of each stage hides part of the variation, so the miss is
  smaller at m = 8 than at m = 4. The price is a long cycle.
- The error always has the same sign here: the formula is a lower bound for the mean cycle.

## Expert skew (64 experts, 8 ranks, 32,768 assignments, five seeds)

| Zipf skew | Slowdown without copies | 1 copy | 4 copies | Up to 8 copies | Worst load, 1 copy | After drift, 0 / up to 8 copies |
|---|---|---|---|---|---|---|
| 0.0 | 1.02 | 1.02 | 1.02 | 1.02 | x 1.00 | 1.01 / 1.01 |
| 0.5 | 1.33 | 1.21 | 1.10 | 1.09 | x 0.91 | 1.36 / 1.38 |
| 1.0 | 1.73 | 1.53 | 1.28 | 1.20 | x 0.89 | 1.79 / 1.80 |
| 1.5 | 2.00 | 1.74 | 1.41 | 1.30 | x 0.88 | 2.05 / 2.08 |

**Hypothesis, expert part: failed as worded.** A split in two should give x 0.5. One copy gives x 0.88 to
0.91. The Lesson 20.4 example gets x 0.5 because the hot rank's whole load is copied to a new, empty
rank. Here three things stop it: the hot rank also hosts seven other experts, the copy adds load to
a rank that already has work, and the second most loaded rank becomes the limit.

After drift the copies are worth nothing. This drift is extreme on purpose (a new random
popularity order). It shows why copies must follow recent statistics.

## Context ring (one attention layer, assumed 5e10 token pairs/s, 0.05 ms setup)

| Link | Tokens | Ranks | Compute / exchange per round (ms) | Speedup |
|---|---|---|---|---|
| 10 GB/s | 131,072 | 2 / 8 / 32 | 85.9/26.9, 5.4/6.8, 0.34/1.73 | 2.00 / 6.52 / 6.38 |
| 50 GB/s | 131,072 | 2 / 8 / 32 | 85.9/5.4, 5.4/1.4, 0.34/0.39 | 2.00 / 8.00 / 27.96 |
| 200 GB/s | 131,072 | 32 | 0.34/0.13 | 32.0 |
| 10 GB/s | 8,192 | 2 / 8 / 32 | 0.34/1.73, 0.02/0.47, 0.00/0.16 | 0.65 / 0.41 / 0.28 |

Compute grows with the square of the block and the exchange grows linearly. So a longer block hides
the exchange. Without setup, they are equal at block = pairs/s * bytes / bandwidth: about 20,500, 4,100 and
1,000 tokens at 10, 50 and 200 GB/s. The setup moves these up a little. More ranks make blocks
shorter, so at 10 GB/s 32 ranks are slower than 8. Short sequences get slower than one rank.

With one slow rank, the others stall as before and the slow rank never stalls. Blocks are passed on
without waiting for its compute.
