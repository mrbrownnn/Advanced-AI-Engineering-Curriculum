# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from software emulation with NumPy.
This lab has no planted bug.

## Tensors (64 steps of 64 x 64 values)

| Tensor / policy | Saturated | Zeroed | Median error | Scale bits per value |
|---|---|---|---|---|
| drift, E4M3 no scale | 1.7e-2 | 8e-5 | 0.027 (max 0.36) | 0 |
| drift, E4M3 delayed 16 | 6.5e-4 | 4e-6 | 0.027 | 0.008 |
| drift, E4M3 current | 0 | 4e-6 | 0.027 | 0.008 |
| normal, E5M2 current | 0 | 0 | 0.053 | 0.008 |
| heavy tail, E2M1 current | 0 | 0.89 | 0.43 | 0.008 |
| heavy tail, E2M1 two-level 16 | 0 | 0.17 | 0.084 | 0.508 |
| heavy tail, E2M1 two-level + rotation | 0 | 0.011 | 0.103 | 0.508 |

E5M2 has twice the error of E4M3 on normal data and never flushes to zero: one bit moved from
precision to range. A delayed scale with history 1 saturates more often than one with
history 16 on normal data (2.3e-4 against 2.7e-5), because a longer history keeps a larger amax.

## Break results

- **Late outlier (one value of 1e6 at step 40).** Delayed 16: the outlier is clipped at step 40.
  Then the scale is too coarse for the 16 steps that remember it, and more than half of the values
  are zeroed in each. Current: exactly one damaged step. MX blocks of 32: 31 neighbours are lost,
  1.2e-4 of all values over the run.
- **Transpose.** `quantize(x.T)` and `quantize(x).T` differ in 0.9% of the elements for E4M3 and
  78.2% for E2M1. Here x has a different size per row. Blocks along rows fit that, and blocks
  across rows do not: the zeroed share is 0.114 against 0.814. Same matrix, same format, other axis.
- **Accumulator, 10,000 x 0.01.** float64 100, BF16 4, E4M3 0.25, E5M2 0.125. The sum stops growing
  when 0.01 is at most half a step.
- **Islands (no drift, loss at step 1600, BF16 0.018, E4M3 current 0.026).** Output layer in E4M3:
  0.026. Master weights in BF16: 0.023. Master weights in E4M3: 0.280, rejected at step 100, because
  most updates are smaller than half a step of the weight. Gradients summed over 16 microbatches in
  E4M3: 0.018, no visible effect. So the master weights matter, and the accumulator does not *in this
  network*: 16 terms of similar size do not stall it. The 10,000-term sum above does.

## Training (boundary: loss 0.05 above BF16 twice in a row; zeroed share above 0.10)

| Recipe | No drift, step 1600 | Drift, step 800 | Drift, step 1600 | Loss / zeroed boundary under drift |
|---|---|---|---|---|
| BF16 reference | 0.018 | 0.050 | 0.018 | never / never |
| E4M3 delayed | 0.022 | 0.056 | 3.044 | 1225 / 1175 |
| E4M3 current | 0.026 | 0.055 | 3.044 | 1200 / 1175 |
| E4M3 MX blocks of 32 | 0.025 | 0.055 | 1.579 | 1225 / 1250 |
| E2M1 current | 0.119 | 3.181 | 3.044 | 100 / 100 |
| E2M1 two-level | 0.090 | 0.955 | 0.946 | 100 / 100 |
| E2M1 two-level + rotation | 0.090 | diverged at 450 | - | 100 / never |

Seeds 1 and 2 give the same picture for E4M3: a gap below 0.01 at step 800, about 3.0 (current) and
1.6 (MX) at step 1600.

**Hypothesis, part by part:**

- "Finer or current scaling lowers clipping": held. Current and block scales never saturate here.
- "Can raise metadata cost or underflow elsewhere": held. MX costs 0.25 bits per value. Current
  scales clip nothing, but turn an outlier into zeros.
- "Short stable runs fail to rule out long-horizon drift": held for E4M3. All three E4M3 recipes
  pass at step 800 and fail by step 1250. The drift was injected, so this shows that the proxy
  *can* miss it. It says nothing about how often real runs drift.

**Results that surprise:**

- Blocks limit the damage, but do not prevent it: 31 useful features share the block with the
  drifting one, and the loss stops at 1.6 instead of 3.0.
- The rotation is best on heavy tails by zeroed share, not by error, and it is the worst recipe
  under drift. It spreads the outlier over its whole block. For an outlier of 100 beside unit
  values, the error on the useful values is 1.23 with rotation and 0.99 without (where 1 means
  "all lost"). The recipe here is a toy with a persistent outlier and no random signs, so it is not
  evidence about NVFP4.
- The zeroed share is not a complete alarm. It warns 25 to 50 steps before the loss for
  per-tensor E4M3, 25 steps *after* it for MX, and never for the rotated recipe, whose values are wrong but not
  zero. Logging the error on useful values, or the block outlier ratio, closes that gap.
