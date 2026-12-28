# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

All times come from one Apple-silicon laptop, one thread, PyTorch CPU, in two separate runs with other work on the machine.
Learners get other numbers. Check the shape of the result, not the values.

## Plain ViT (D 192, 3 blocks, FP32, first run; the FLOP crossover is at N = 1152)

| N | GFLOP | math: ms | GFLOP/s | peak MB | fused: ms | GFLOP/s | peak MB |
|---|---|---|---|---|---|---|---|
| 4 | 0.011 | 0.26 | 41 | 0.0 | 0.23 | 46 | 0.0 |
| 16 | 0.043 | 0.31 | 139 | 0.2 | 0.29 | 150 | 0.2 |
| 64 | 0.179 | 0.60 | 297 | 0.7 | 0.59 | 306 | 0.7 |
| 196 | 0.609 | 1.97 | 309 | 2.1 | 1.52 | 400 | 2.1 |
| 576 | 2.293 | 8.94 | 257 | 10.6 | 6.14 | 374 | 6.2 |
| 1024 | 5.134 | 24.70 | 208 | 29.9 | 14.25 | 360 | 11.0 |
| 1936 | 13.774 | 71.87 | 192 | 98.9 | 39.23 | 351 | 20.8 |

| Exponent of time against FLOPs (run 1 / run 2) | 4-16 | 16-64 | 64-196 | 196-576 | 576-1024 | 1024-1936 |
|---|---|---|---|---|---|---|
| math | 0.12 / 0.15 | 0.47 / 0.41 | 0.97 / 0.96 | 1.14 / 1.17 | 1.26 / 1.26 | 1.08 / 1.11 |
| fused | 0.15 / 0.15 | 0.50 / 0.49 | 0.78 / 0.73 | 1.05 / 1.06 | 1.04 / 1.05 | 1.03 / 1.02 |

**Hypothesis: held, with one correction.**

- *Time tracks FLOPs better at large N than at small N*: held for both backends. From 4 to 16 tokens FLOPs grow 4x and time grows
  about 1.2x, because fixed overhead dominates.
- Correction: "tracks" does not mean "equals" for the math backend. Its exponent goes **above** 1 (1.26 from 576 to 1024), so a FLOP
  forecast made at N = 576 is too optimistic. That backend writes the full N x N score matrix for every head. Peak memory shows
  it: 98.9 MB against 20.8 MB at N = 1936. The fused kernel does the same FLOPs and stays within 1.02 to 1.06.
  The memory explanation is an inference from the two backends. This run does not measure cache misses.
- *Equal token counts do not give equal latency across architectures*: held. That follows partly from the design, since
  the toys have different FLOPs. The useful question is whether FLOPs explain the ratio:

| N | FLOP ratio plain / hierarchical | Time ratio, run 1 / run 2 |
|---|---|---|
| 196 | 1.90 | 1.53 / 1.37 |
| 576 | 2.06 | 1.83 / 1.82 |
| 1024 | 2.20 | 2.13 / 2.15 |

At 196 tokens FLOPs overstate the advantage of the hierarchical encoder. Its FLOP/s are lower there.

## Attention share

| N | Share of FLOPs | Share of time, math | fused |
|---|---|---|---|
| 196 | 0.15 | 0.38 | 0.23 |
| 576 | 0.33 | 0.55 | 0.47 |
| 1024 | 0.47 | 0.71 | 0.56 |
| 1936 | 0.63 | 0.83 | 0.71 |

Attention takes more time than its FLOPs suggest. Softmax is not in the formula, and it touches N x N values. In time, the math
backend passes one half before N = 576, far below the FLOP crossover at 1152.

## Breaks

- Cold first call: 3.7x to 3.8x the median for the smallest input, about 1.1x for the largest. The very first call of the process also
  pays one-time setup. A cold run therefore damages small inputs most and flattens the curve.
- Switched backend: the exponent from 576 to 1024 drops from 1.26 to about 0.6. A reader would report that "attention gets cheap above 576
  tokens". `find_mixed_conditions` returns `["backend"]`.
- BF16 is about 10x slower per image than FP32 on this CPU (19.9 against 2.0 ms). FLOPs are equal. It reflects this
  processor and PyTorch build, and it says nothing about a GPU.

The bootstrap intervals are narrow because they resample runs of one process. Between the two processes the 64-196 exponent of the
fused backend moved from 0.78 to 0.73. The honest unit is the process.
