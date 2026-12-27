# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. Quality numbers come from toy models that were really run. All times are
simulated from `device.py`.

## Planted bug

`starter/bugged_fid.py` centers every batch on its **own** mean and pools the within-batch scatter. The spread between
batch means is lost. With shuffled batches the batch means are nearly equal and the pooled value is an unbiased
covariance estimate, so the smoke test passes. When workers send one prompt per batch, the variance between prompts
disappears from both covariances.

| Toy features, n = 4000, batches of 100 | Definition | Service, shuffled | Service, grouped by prompt |
|---|---|---|---|
| full-28-cfg | 0.107 | 0.106 | 0.042 |
| distilled-4 | 1.045 | 1.046 | 0.464 |

On the test data (three prompts, stored in order) the definition gives 1.566. The service gives 1.566 with one batch
per side and 0.72 with batches of 200, 50, or 7.

Shortest route: keep the images fixed and change only the grouping. FID is a function of two sets, so the value may not
move. Fix: keep the count, the sum, and the sum of outer products, and center once at the end with the global mean and
the divisor N - 1. A running mean with the between-batch correction term is also right. Shuffling before batching
only hides the bug.

## FID and the noise floor

| n per side | Real-vs-real mean (spread) | full-28-cfg | distilled-4 |
|---|---|---|---|
| 100 | 0.170 (0.329) | 0.295 | 1.249 |
| 500 | 0.037 (0.096) | 0.149 | 1.068 |
| 1000 | 0.019 (0.042) | 0.125 | 1.100 |
| 4000 | 0.004 (0.010) | 0.111 | 1.080 |

| Slice, n = 1000 | Floor spread | full-28-cfg | distilled-4 |
|---|---|---|---|
| disc | 0.002 | 0.166 | 0.180 |
| square | 0.008 | 0.185 | 0.154 |
| cross | 0.010 | 0.131 | 0.033 |
| ring (never distilled) | 0.021 | 0.194 | 5.195 |

**Hypothesis, FID part: did not hold.** No slice has a difference within the real-vs-real spread. The nearest is disc
(0.013 against 0.002). Two reasons to state:

- Toy features have 16 dimensions, so n = 1000 is a large sample. With 2048-dimensional features the same n gives a
  covariance that is not even full rank, and the hypothesis may well hold there. This lab cannot decide that.
- The rule uses the spread of real images only. Generated samples add their own variation, and each slice has a single set
  of 1000 images per model. The small disc difference needs a second set of seeds before anyone relies on it.

The sign of the difference changes by slice. Without ring, the distilled model looks better: 0.092 against 0.118 at
n = 3000. With ring it is about ten times worse. That ring fails follows from leaving it out of the distillation; how much
it fails, and that the other slices hide it, is the lesson.

## Resize mismatch

Real against real at n = 4000: 0.002 with the same treatment, 0.185 when one side went through nearest-neighbour
8x8 and back, 0.969 for bilinear. Both sides bilinear: 0.001. A preprocessing mismatch alone is larger than the whole
FID of the full model.

## Frontier (FID at n = 2000)

| Configuration | ms at b = 1 | ms/image at b = 4 | FID | Right shape | On FID frontier |
|---|---|---|---|---|---|
| full-28-cfg | 1755 | 1328 | 0.147 | 0.986 | no |
| full-28 (no guidance) | 1195 | 768 | 0.026 | 0.710 | yes |
| full-8-cfg | 555 | 428 | 0.266 | 0.989 | yes |
| full-4-cfg | 315 | 248 | 0.359 | 0.991 | yes |
| distilled-4 | 235 | 168 | 0.949 | 0.762 | yes |

The best FID belongs to the model that draws the wrong shape for 29% of the prompts. Wrong shapes are still realistic
shapes, and FID over all prompts never looks at the prompt. A frontier on FID alone drops the full guided model and keeps
this one. Learners should add an alignment limit before they choose. With one, full-4-cfg and full-8-cfg are strong
candidates, and ring requests must not go to the distilled model.

VAE share: 60/1755 = 3% for the full model and 60/235 = 26% for the distilled one.

## Synchronization

Synchronized and warm: text 15.1, denoiser 160.1, VAE 60.1 ms. One sync at the end of a cold run: 0.1, 0.1, and
2634.9 ms. The second profile blames the VAE for all device work and for 2400 ms of compilation.

## P50 and P99 (gain of distilled over full)

| Scenario | No retries: P50, P99 | 2% retries of 400 ms: P50, P99 |
|---|---|---|
| no queue | 6.8x, 6.8x | 6.8x, 3.3x |
| same arrival rate (full at 70% load) | 12.1x, 30.7x | 12.2x, 23.9x |
| same utilization (both at 70% load) | 6.8x, 6.8x | 6.7x, 6.4x |

**Hypothesis, latency part: conditional.** The P99 gain is smaller when a rare fixed cost sits in the tail and there is
little queueing. That follows directly from the assumed retry. When both models face the same arrival rate, the gain is
larger at P99, because the faster model removes most of the queue. Incident GM6.1 therefore points to a fixed cost, or
to traffic that grew with the new capacity. These numbers are properties of the assumptions, not of any real server.

## Blinded comparison

20 pairs need 15 wins (two-sided sign test, 5%). 13 of 20 does not show a preference, and it does not show equality either.
