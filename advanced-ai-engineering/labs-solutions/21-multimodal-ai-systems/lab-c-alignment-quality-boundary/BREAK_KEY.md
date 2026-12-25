# LAB C key

No planted bug in this lab. All results are synthetic.

## Timing (10 s streams, audio delay 50 ms, video delay 180 ms, 30 ms jitter)
| case | skew error after mapping | what detects it |
|---|---:|---|
| clean | 0 ms | arrival gap alone would have shown about 129 ms |
| wrap | 0 ms | handled by signed modular differences |
| report offset 40 ms | 40 ms | nothing inside the streams; needs a shared-clock check (NTP/PTP health) or a known sync event |
| 1 % rate error | up to 49.7 ms | rate estimated from successive sender reports: 90,900 Hz |

The first hypothesis holds for jitter and wrap, **not** for a wrong sender reference clock,
and not for drift until the rate is re-estimated (this package estimates it but does not
re-map with it). Median wait after a window ends is about 160 ms for both window lengths
(the slow stream's lag), while the time to the first emit is about 0.65 s for 0.5 s windows
and 2.17 s for 2 s windows.

## Boundary (lower 95 % bound, points, mean over 5 seeds, n = 1600 per slice)
| setting | positions | general | small print | chart | late evidence | aggregate passes |
|---|---:|---:|---:|---:|---:|---|
| px200704 | 252 | -13.7 | -59.0 | -52.6 | -38.6 | 0/5 |
| px401408 | 480 | -2.1 | -45.7 | -28.5 | -13.9 | 0/5 |
| px1003520 | 1,222 | 0.0 | -11.4 | -3.2 | -0.9 | 3/5 |
| pruned | 1,345 | 0.0 | -9.0 | -2.4 | -20.7 | 0/5 |

So 1,222 positions can pass the aggregate while small print and chart fail: CLM-018 holds
**in this synthetic suite, partly by construction**. No compressed setting passes all
slices here. This differs from the Lesson 21.6 table, where 1,222 is admissible: both are
synthetic, with different assumed slice needs.

Small suites mislead in both directions: at n = 50 the 1,222 setting passes the aggregate
on only 1 of 5 seeds; at n = 200 on 4 of 5. An interval that fails to clear the margin is
not proof of harm.
