# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug file. Its breaks are
wrong comparisons. Planted bugs are in labs A and E.

All numbers are from toy encoders on synthetic features. They say nothing about released models.

## Reference results (error, mean of 3 seeds, 120 steps per probe)

| Encoder, task | State 0 | 1 | 2 | 3 | 4 | 5 | 6 | Weighted |
|---|---|---|---|---|---|---|---|---|
| cluster, phone | 0.499 | 0.619 | 0.635 | 0.629 | 0.642 | 0.662 | 0.672 | 0.596 |
| cluster, speaker | 0.308 | 0.383 | 0.400 | 0.436 | 0.464 | 0.464 | 0.481 | 0.392 |
| denoise, phone | 0.571 | 0.644 | 0.670 | 0.643 | 0.676 | 0.704 | 0.709 | 0.651 |
| denoise, speaker | 0.314 | 0.383 | 0.394 | 0.417 | 0.422 | 0.436 | 0.439 | 0.403 |

| Encoder, task | Last minus weighted, 95% | Best single minus weighted, 95% |
|---|---|---|
| cluster, phone | +0.076 [+0.036, +0.115] | -0.097 [-0.204, +0.010] |
| cluster, speaker | +0.089 [+0.077, +0.101] | -0.083 [-0.119, -0.047] |
| denoise, phone | +0.058 [+0.032, +0.084] | -0.080 [-0.154, -0.006] |
| denoise, speaker | +0.036 [-0.027, +0.099] | -0.089 [-0.101, -0.077] |

## Hypothesis: first part held, second part failed

- **Weighted sum matches or beats the last layer: held.** It is better in three of four cells and
  tied in the fourth. The last layer is the worst single layer everywhere.
- **Phone weight in the middle, speaker weight lower: not supported.** Both tasks read best from
  state 0, and the error grows with depth. The phone weights are spread (cluster: 0.34 on
  state 0, 0.24 on state 3) and move between encoders. Speaker weight does sit low, on states 1 and 2.
- The shape of this profile depends on the toy. While the toy was being built, an easier language with
  positions inside state 0 gave a small phone peak in the middle layers (about 1 point). A student
  who claims a general law from either version is wrong.

## Weights are not layer importance

For speakers, state 0 is the best single layer and gets a weight of 0.001. The probe trains the weights
and the linear layer together, from a plain average, with training loss as the only signal. One
seed on the cluster encoder with longer training:

| Task, steps | Weight on state 0 / state 1 | Weighted error | State 0 error |
|---|---|---|---|
| speaker, 120 | 0.001 / 0.404 | 0.350 | 0.258 |
| speaker, 1500 | 0.000 / 0.999 | 0.367 | 0.242 |
| phone, 120 | 0.254 / 0.201 | 0.557 | 0.471 |
| phone, 1500 | 1.000 / 0.000 | 0.481 | 0.481 |

Phones: the weights had not converged at 120 steps; later they find state 0. Speakers: the training loss
reaches 0.003 from either layer, so the data cannot tell them apart, and the softmax keeps the layer
that got ahead early. More steps do not repair this. A held-out single-layer curve does.

## Breaks

1. Unequal budgets (last layer 500 steps, weighted 10): last minus weighted becomes -0.206, -0.172,
   -0.236, -0.192. The ranking flips in all four cells, and every interval excludes 0.
2. Without per-layer scaling, the speaker weight moves from states 1-2 to states 4-5 (0.34 and
   0.49 for the cluster encoder). The scale of the states differs by layer, so the raw weight mixes scale and use.

## Limits a good report names

- Three seeds vary probe data and initialization. The encoder is one training run per recipe, so the
  intervals do not support "denoise is worse than cluster".
- With 2 degrees of freedom the intervals are wide and depend on normality.
