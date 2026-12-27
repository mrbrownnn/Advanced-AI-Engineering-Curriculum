# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug (it is in LAB B).
The breaks are changes of one contract field. All numbers are from the reference run:
3 sampling replicates of 2,000 points, one training seed.

## Schedules

| | Terminal alpha-bar | First step with SNR < 1 | Steps with alpha-bar < 0.01 |
|---|---|---|---|
| linear | 4.0e-5 | 260 | 327 of 1,000 |
| cosine | 2.4e-9 | 497 | 65 of 1,000 |

## Matching contracts (trained)

Baselines: fresh data 0.023, one Gaussian with the right mean and covariance 0.169.

| Schedule / target | Distance | Near a mode |
|---|---|---|
| linear / epsilon, x0, v | 0.048, 0.065, 0.045 | 0.85, 0.97, 0.88 |
| cosine / epsilon, x0, v | 0.025, 0.058, 0.022 | 0.94, 0.99, 0.96 |

- The perfect denoiser gives 0.025 and 0.99, so the reverse chain itself is sound.
- The raw loss falls towards 0 at high noise for epsilon, and rises to 0.37 for x0. Neither says
  how good the network is. Beside the lowest possible loss, the gap is almost all in the first
  bucket (linear, epsilon: 0.474 against 0.407; at most 0.013 elsewhere). That bucket decides
  how sharp the clusters are, which is what `near a mode` shows.
- Do not rank targets from this table. One training seed, 2-D data, one small network.

## Break table

Location error and spread ratio are (x, y).

| Break | Distance, perfect | Distance, trained | Location error, perfect | Spread, perfect | Near a mode, perfect / trained |
|---|---|---|---|---|---|
| none | 0.025 | 0.048 | (-0.00, +0.02) | (1.01, 1.00) | 0.99 / 0.85 |
| cosine sampler | 0.090 | 0.096 | (-0.07, -0.05) | (0.92, 0.92) | 0.93 / 0.67 |
| output read as v | 0.102 | 0.098 | (-0.08, -0.08) | (0.91, 0.92) | 0.99 / 0.76 |
| output read as x0 | 2e10 | 55 | diverges | diverges | 0.01 / 0.02 |
| start at step 700 | 0.018 | 0.043 | (+0.00, +0.01) | (1.00, 1.00) | 0.99 / 0.85 |
| start at step 300 | 0.087 | 0.084 | (-0.08, -0.07) | (1.05, 1.03) | 0.99 / 0.85 |
| data in 0..255 | 0.336 | 0.346 | (-0.32, -0.38) | (1.10, 0.98) | 0.99 / 0.75 |

**Hypothesis: held in part.**

- Held: the cosine sampler, the v reading, the start at step 300 and the unscaled data give
  the same shift in the perfect and the trained model, many times the replicate sd. The error
  belongs to the contract. More training cannot remove it.
- Failed for "start at step 700": no visible damage. The remaining signal amplitude there is
  0.083, small against this data. At step 300 it is 0.63. A mismatch must be large enough to matter.
- "Not random noise" needs care for the x0 reading: it diverges. The error is systematic, but
  the output carries no structure. This is the only break that nobody could overlook.

Points to look for in a good report:

- With the perfect model, the v reading leaves 99% of the points inside a cluster. Each point
  looks right. Only the proportions are wrong: mass moves towards the origin, and the spread falls by about
  9%. This is the toy form of gray, low-contrast images, and a few favourite samples do not show it.
- Unscaled data fails for a reason that is not the network. The terminal amplitude 0.0063 times a
  pixel mean near 165 is about 1 unit, as large as the noise. The model expects that offset
  in its first input, and pure noise does not have it. The samples come out darker on both axes.
- Separating the v reading from the cosine sampler in Incident GM2.1: both shrink the spread by a
  similar amount, so the spread alone cannot tell them apart. Change one field at a time with
  fixed seeds, or read the configuration.

## Guard

It passes the matching cell and names exactly one field in each break. It compares recorded
settings only. A checkpoint whose recorded setting is wrong, or data scaled differently from
what was recorded, still gets through.
