# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted file; the breaks are made by the learner.

## Reference run: cost of a 1024 x 2048 matrix, one input row

| Artifact | Bits per weight | Nominal | Resident | Peak in one call | Path | NumPy time ratio |
|---|---|---|---|---|---|---|
| INT8 g=128 | 8.125 | 4x | 3.94x | 2.26x | tiled | 81 |
| INT4 g=128 | 4.125 | 8x | 7.76x | 3.01x | tiled | 659 |
| INT4 g=32 | 4.500 | 8x | 7.11x | 2.90x | tiled | 663 |
| INT4 g=8 | 6.000 | 8x | 5.33x | 0.29x | fallback | 692 |
| INT4 g=24 | 4.672 | 8x | 6.85x | 0.29x | fallback | 665 |

A peak below 1x means that one call needs *more* memory than float32: the fallback rebuilds
the full float32 matrix next to intermediate copies. At batch 64 the time ratios fell to
about 8 (INT8) and 55-57 (INT4), because the unpacking cost is spread over more rows.
Times vary by machine. The runtime's tile size and copies set the peak, so peak ratios
describe this toy runtime only.

**Hypothesis: held** for memory (every artifact) and for time (every artifact was slower).
The time part was close to certain in advance: NumPy has no quantized kernel.

## Reference run: accuracy change against float32 [95% interval], 3,000 items

| Arm | Calibration domain (float32 0.714) | Shifted domain (float32 0.543) | Shifted logit RMSE |
|---|---|---|---|
| W8 g=128 | +0.001 [-0.002, +0.004] | -0.001 [-0.004, +0.002] | 0.0065 |
| W4 g=128 | -0.008 [-0.018, +0.001] | -0.015 [-0.026, -0.004] | 0.0713 |
| W4 g=32 | -0.008 [-0.016, +0.000] | -0.006 [-0.016, +0.005] | 0.0623 |
| W4 g=8 | -0.002 [-0.010, +0.005] | -0.005 [-0.013, +0.004] | 0.0482 |
| W4 g=24 | -0.004 [-0.013, +0.004] | -0.008 [-0.018, +0.003] | 0.0613 |
| W8A8 plain | -0.020 [-0.032, -0.009] | -0.012 [-0.021, -0.002] | 0.0578 |
| W8A8 smoothed | +0.002 [-0.000, +0.004] | **+0.097 [+0.082, +0.111]** | **0.1692** |

The last row is a surprise worth discussing. Smoothed W8A8 clips the channels that grew
in the shifted domain at their calibration range. That is the largest numerical error of
all arms, yet accuracy rises, because the clipping undoes part of a shift that hurts the
float32 model too. It is luck of this toy shift, not a benefit of quantization. Good
answers gate on agreement with the baseline as well as on accuracy.

## Expected answers

- Float32 scales with float16 storage: codes near a rounding boundary change by one. The
  damage is far below what the accuracy test can see; the code-level test finds it.
- Fallback signs in the log: `unpack_int4_full`, `dequantize_full`.
- File bytes exceed the tensor total because of the JSON header and 4096-byte alignment.
