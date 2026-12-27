# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_openloop.py` filters the whole sequence once, then feeds
`s["h"][:, start + k - 1]` into the recurrent step at every k. That h was built from the
real frames up to step start + k - 1. Only z is the model's own prediction, so the code looks like an
open-loop rollout but is nearly a one-step prediction. Fix: start from h at `start - 1` and carry
the h that the rollout produces. (Lesson WM2.2, common failure: observations inside imagination.)

| Mean of 2 seeds, 400 updates | H = 1 | 5 | 15 | 30 |
|---|---|---|---|---|
| full, bugged | 0.12 | 0.14 | 0.13 | 0.14 |
| full, fixed | 0.12 | 0.19 | 0.30 | 0.41 |
| no stochastic path, bugged | 0.23 | 0.34 | 0.33 | 0.34 |
| no stochastic path, fixed | 0.23 | 0.41 | 0.57 | 0.72 |
| no deterministic path, bugged and fixed | 0.41 | 0.98 | 1.24 | 1.38 |

Shortest routes: the error is flat in H, which open-loop error should not be; or change future
frames and see the forecast change. The variant without a deterministic path is not affected,
because it ignores h_{t-1}. So the bug also exaggerates the benefit of the deterministic path.

## Reference ablation (mean of 3 seeds, 400 updates)

| | Full | No deterministic | No stochastic |
|---|---|---|---|
| Position error, H = 1 / 5 / 15 / 50 | 0.13 / 0.21 / 0.32 / 0.48 | 0.37 / 0.94 / 1.24 / 1.39 | 0.22 / 0.38 / 0.53 / 0.77 |
| Recall accuracy at lag 5 / 15 / 30 / 50 | 1.00 at all | 0.50 / 0.50 / 0.50 / 0.49 | 1.00 at all |
| Object: energy score | 0.580 | 0.495 | 0.719 |
| Object: squared error, one sample | 0.606 | 0.666 | 0.520 |
| KL, nats per step | 0.69 | 0.91 | 0.78 |

## Reference free-bits experiment (mean of 3 seeds, 300 updates, beta_dyn 1)

| Free bits, beta_rep | KL | x from z | x from (h, z) | object from z | object from (h, z) |
|---|---|---|---|---|---|
| on, 0.1 | 0.83 | 0.44 | 0.97 | 0.81 | 0.92 |
| off, 0.1 | 0.59 | 0.24 | 0.96 | 0.83 | 0.93 |
| on, 1 | 0.71 | 0.34 | 0.94 | 0.61 | 0.80 |
| off, 1 | 0.03 | 0.06 | 0.89 | -0.01 | -0.05 |

`--beta-dyn 0.5` (1 seed) gives the same picture: KL 0.03 only for "off, 1".

## Did the hypothesis hold? In part.

1. **Deterministic path: held.** Without it the error is higher at every horizon, and recall is chance
   even at lag 5. The full model trains on 32-step sequences and still recalls at lag 50.
2. **Stochastic path: depends on the metric.** The energy score agrees with the hypothesis.
   Squared error says the opposite, because the average of two outcomes minimizes it. This
   follows from the metric, not from this model: a perfect sampler has a one-sample squared
   error of 1.0 here and an averaging model has 0.5. A report with squared error only would
   conclude that the stochastic path hurts.
   The full model at 0.58 is far from the ideal 0.354, so it has not learned the coin well after
   400 updates. The variant without a deterministic path scores better, probably because it must put more into z.
3. **Free bits: not on their own.** Removing them lowers the KL but the object stays readable. Collapse
   appears only when beta_rep is also 1. In this toy, either protection is enough.
   This says nothing about long training on images.

## Points to look for

- A low R^2 for x from z alone is not collapse. Position is predictable, so h carries it and z
  need not repeat it. The object after a drop is not predictable, so its loss from (h, z) is the real sign.
- x from (h, z) stays at 0.89 in the collapsed model. h knows the actions, hitting a wall fixes the position,
  and even 0.03 nats per step adds up. So a probe of a predictable quantity cannot prove that z is healthy.
- The object needs ln 2 = 0.69 nats at a drop. With 1 free nat, that surprise on its own gives no KL gradient.
- The bound of Lesson WM2.1 is a worst case. Measured error rises and then flattens, because walls limit x.

## Design disclosure

The cue has size 3. With size 1, the full model did not encode it within 1,000 updates, and recall was
chance for every variant: the reconstruction gain of one pixel in one frame of 32 was too small. That is
a representation error (§03), and a good extension: set the cue to 1 in `world.py` and find what brings it back.
The recall test is then only about whether an encoded cue is kept.
