# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_sampler.py` computes the mean of each move from the alpha-bar pair of that move,
but takes the variance from a table built once from the per-step training betas. The table is the
posterior variance of a move of length 1. For longer moves it is too small. This is the common
failure named in Lesson GM2.3: DDPM's per-step variance reused with skipped steps.

With n = T every move has length 1, so the full chain is right and hides the bug.

| Steps | One Gaussian, sd 0.5: bugged | fixed | Mixture distance: bugged | fixed |
|---|---|---|---|---|
| 1000 | 0.493 | 0.493 | 0.025 | 0.025 |
| 500 | 0.348 | 0.486 | 0.121 | 0.028 |
| 100 | 0.164 | 0.471 | 0.292 | 0.031 |
| 20 | 0.084 | 0.396 | 0.376 | 0.069 |

(4,000 points, perfect denoiser.) At 50 steps on the mixture, 99% of the points still sit inside a
cluster: the samples look clean but have lost variety. The fixed sampler also loses spread at
20 steps. That part is honest discretization error, so "less spread" alone does not prove the bug.

Shortest route: fix x_t, make one move from 999 to 500 many times, and compare the sd with
`ddim_sigma(abar[999], abar[500], 1)`. The mean agrees, the sd does not.
Fix: `variance = (1 - alpha) * (1 - abar_next) / (1 - abar_t)`, from the pair of the move.

## Frontier (trained networks, trailing spacing, 4 seeds, tolerance 0.02)

Distance at each NFE. Noise floor 0.025 +- 0.020.

| Network, sampler | 1000 | 100 | 50 | 20 | 10 | 5 | 2 | Smallest accepted |
|---|---|---|---|---|---|---|---|---|
| linear epsilon, DDIM | 0.043 | 0.044 | 0.046 | 0.059 | 0.096 | 0.184 | 0.351 | 50 |
| linear epsilon, eta 1 | 0.044 | 0.042 | 0.044 | 0.070 | 0.125 | 0.209 | 0.372 | 50 |
| cosine epsilon, DDIM | **0.273** | 0.480 | 0.618 | 1.37 | 3.29 | 7.48 | 94 | 1000 |
| cosine epsilon, eta 1 | 0.027 | 0.030 | 0.081 | 0.306 | 0.485 | 1.50 | 94 | 100 |
| cosine v, DDIM | 0.032 | 0.032 | 0.033 | 0.037 | 0.051 | 0.103 | 0.275 | 20 |
| cosine v, eta 1 | 0.025 | 0.020 | 0.018 | 0.037 | 0.060 | 0.125 | 0.268 | 50 |

**Hypothesis: held for linear epsilon and cosine v, failed for cosine epsilon.**

- Where it held, DDIM is flat down to 50 or 20 steps. Below that the loss grows smoothly, by
  at most about a factor of two per halving of the steps. "Degrades sharply" is generous on this toy.
- Cosine epsilon with eta = 0 fails even at 1,000 steps. The perfect denoiser on the same schedule
  gives 0.028 at 50 steps, so the sampler is not at fault. The terminal alpha-bar is 2.4e-9, so
  turning a noise error into an x0 error multiplies it by about 20,000 on the first move.
  With eta = 0 nothing later replaces that error. With eta = 1 and small moves, fresh noise
  washes it out. With v-prediction the factor is bounded and the problem is gone. Only the
  target changed between those two networks. This is the pairing advice of Lessons GM2.1 and GM2.2.
- No sampler here clips x0. Many real samplers do, which would hide part of this error.
- The rule returns 1000 for cosine epsilon with DDIM, but 0.273 is a bad reference. The rule compares; it does
  not judge the reference. That is why the absolute distance must be reported.
- At 20 steps, linear DDIM has a mean loss of 0.016, below the tolerance, but its interval reaches
  0.026. Four seeds do not settle it.
- Wall time follows NFE: about 0.58 ms per call at 1,000 steps and 0.59 at 10 (author's CPU, 2,000 points, tiny
  MLP). A real image model has a different per-call cost and extra stages.

## Spacing, eta, few steps (perfect denoiser, 8 seeds)

- `leading` against `trailing`: no measurable harm. Linear DDIM, 50 steps: 0.031 and 0.033. The first
  leading step still has a signal amplitude of only 0.008 (linear) or 0.030 (cosine), small
  against this data. At 5 steps leading is no worse (0.195 against 0.199). The expected break did
  not appear. It needs more signal at the first step or data with a larger mean; LAB A's 0..255 cell
  and its start at step 300 show both.
- `linspace` is worse at few steps: 0.242 against 0.199 at 5 steps (linear, eta 0). It spends a call on
  index 0, where little is left to remove, so the other moves are longer.
- Very few steps shrink the spread: 0.59 at 50 steps, 0.38 at 5, 0.11 at 2 (linear, eta 0). The first
  x0 estimate is close to the data mean, and few moves remain to leave it. In images: gray, average.
- eta 1 needs more steps than eta 0 for the same distance: 0.121 against 0.095 at 10 steps (linear).

## Pairing

20 against 50 steps, 24 seeds: sd of the difference 0.0042 with shared starting noise, 0.0084 with
separate noise. The variance ratio is about 3.9, so the separate design needs about 4 times the seeds.
The gain is modest because both designs already share the reference data of each seed.
