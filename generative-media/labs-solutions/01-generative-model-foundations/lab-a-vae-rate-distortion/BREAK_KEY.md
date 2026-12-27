# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab: the break is collapse.
All numbers come from the reference on CPU: 2,000 steps, 2,048 held-out images, nats per image.

## Rate and reconstruction, MLP decoder, latent 16 (seeds 0, 1, 2)

| beta | ELBO | Reconstruction | Rate | Active of 16 |
|---|---|---|---|---|
| 0.25 | -24.14, -24.10, -24.17 | 6.12, 6.11, 6.32 | 18.02, 17.99, 17.85 | 16, 16, 16 |
| 1 | -18.15, -17.96, -18.07 | 12.38, 11.99, 12.29 | 5.77, 5.97, 5.77 | 8, 9, 11 |
| 4 | -23.76, -23.77, -23.75 | 23.75, 23.77, 23.75 | 0.00, 0.00, 0.00 | 0, 0, 0 |

- **First half of the hypothesis: held** for every seed. The direction is close to guaranteed,
  because beta is the price of rate in the loss. The size is not: at beta 4 the MLP decoder
  collapses completely, without any strong decoder.
- The ELBO is best at beta 1, which is the value that optimizes it. At beta 0.25 the
  reconstruction reaches the noise floor (6.3 nats), but the bound gets worse by 6 nats.
- Latent size at beta 1, seed 0: rate 3.03 (2 dimensions), 4.94 (4), 5.56 (32, of which 7 active).
  The ELBO is best at 4 (-17.83), which is the number of real factors. One seed only.
- `bpd_bound` is an upper bound on the true value, because the ELBO is a lower bound on log p(x).

## Collapse, latent 16 (seeds 0, 1, 2)

| Arm | ELBO | Rate | Below 0.01 nats | Probability change | Resample cost |
|---|---|---|---|---|---|
| MLP, beta 1 | -18.15, -17.96, -18.07 | 5.77, 5.97, 5.77 | 8, 7, 5 | 0.191, 0.191, 0.188 | 31.2, 31.7, 30.7 |
| autoregressive, beta 0.25 | -23.86, -23.91, -23.76 | 18.46, 18.51, 18.46 | 0, 0, 0 | 0.239, 0.233, 0.232 | 76.9, 74.2, 75.9 |
| autoregressive, beta 1 | -17.08, -17.19, -17.15 | 2.02, 2.37, 2.05 | 6, 7, 6 | 0.096, 0.103, 0.095 | 6.8, 8.1, 6.6 |
| same, annealed | -17.45, -17.61, -17.66 | 3.99, 4.05, 3.89 | 3, 5, 2 | 0.148, 0.139, 0.140 | 16.8, 15.0, 14.6 |
| autoregressive, beta 4 | -17.09, -17.21, -17.21 | 0.00, 0.00, 0.00 | 16, 16, 16 | 0.011, 0.012, 0.012 | 0.0, 0.0, 0.0 |

**Second half of the hypothesis: did not hold at beta 1.** Only 6 to 7 of 16 dimensions fall
below 0.01 nats, which is not "most". The code is used less, not ignored: the rate drops to
about a third of the MLP's, and a wrong code still costs 7 nats. Full collapse needs beta 4.

What a strong report notices:

- **The count is a weak test.** The MLP decoder has as many low-KL dimensions (8, 7, 5), yet a
  wrong code costs it 31 nats. It has more dimensions than it needs. Unused dimensions are not
  an unused code (Lesson GM1.2, Knowledge Check).
- **The count depends on training length.** With 3,000 steps the autoregressive arm at beta 1
  had 9, 10, 9 dimensions below 0.01, just over half, and the MLP arm had 9, 9, 7. The verdict
  on the literal hypothesis flips with the budget; rate and resample cost barely move.
- **The code is worth almost nothing to this decoder.** Its ELBO at beta 1 and at beta 4 is the
  same within seed noise (-17.14 and -17.17 on average). The ELBO alone cannot show collapse.
- **Annealing raises the rate and does not improve the bound.** The ELBO is 0.4 nats worse.
  It is a way to get a used code, not a better likelihood, at least with this schedule.

At beta 4 the probability change is 0.011, not exactly 0. The decoder still has small weights
on z; the cost of 0.0 nats shows they do not matter.
