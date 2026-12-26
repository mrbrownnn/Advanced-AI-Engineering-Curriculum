# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_trainer.py` calls `compute_old_log_prob` inside the minibatch loop, so the
"old" policy is refreshed before every minibatch. The ratio is then always 1. The clip
never acts, and the four minibatches are four plain policy gradient steps. Fix: compute
old log-probs once, right after sampling.

It is easy to miss because zero clip fraction is the *correct* reading on the first
minibatch, and for a run with one minibatch per batch.

| First 20 steps, 20 seeds, lr 2.0 | Buggy: upper / lower / largest ratio | Repaired |
|---|---|---|
| minibatch 0 | 0 / 0 / 1.00 | 0 / 0 / 1.00 |
| minibatch 1 | 0 / 0 / 1.00 | 0.094 / 0.073 / 4.35 |
| minibatch 2 | 0 / 0 / 1.00 | 0.137 / 0.114 / 4.35 |
| minibatch 3 | 0 / 0 / 1.00 | 0.155 / 0.133 / 2.36 |

Second symptom: with the bug, every eps_h gives the same entropy curve to the last digit
(delay 0.0, interval [0, 0]). A setting that changes nothing is a reason to check whether
it is connected.

## Exact enumeration (fixtures/tiny.json)

| Estimator (token sums averaged over the group, unless noted) | Scale | Cosine | Residual |
|---|---|---|---|
| no baseline; leave-one-out | 1 | 1 | 0 |
| group mean, G = 3 | 2/3 = (G-1)/G | 1 | 0 |
| group mean / sample std, binary reward, G = 3 | 1.155 | 1 | 0 |
| group mean / population std, binary reward, G = 3 | 1.414 | 1 | 0 |
| group mean / sample std, graded reward | 1.532 | 0.940 | 0.554 |
| group mean / population std, graded reward | 1.876 | 0.940 | 0.678 |
| leave-one-out, `seq-mean-token-mean` | 0.619 | 0.952 | 0.199 |
| leave-one-out, `token-mean` | 0.500 | 0.996 | 0.046 |
| GAE, rough critic, lambda 0 / 0.5 / 0.95 / 1 | 0.698 / 0.895 / 0.994 / 1 | 0.585 / 0.899 / 0.999 / 1 | 0.968 / 0.435 / 0.040 / 0 |
| GAE, exact critic, lambda 0 or 1 | 1 | 1 | 0 |

- Std normalization keeps the direction with a binary reward and G = 3 only because every
  mixed group then has the same std (0.577 for the sample convention). It is a special case.
  With a graded reward the std depends on the group, and the direction changes.
- The two std conventions differ by sqrt(3/2) = 1.2247 at G = 3, a constant for fixed G.
- `token-mean` is closer to the gradient than `seq-mean-token-mean` in this example. Neither
  is exact: both make the weight of a response depend on lengths.
- With an exact critic, lambda = 0 also has less noise than lambda = 1 (noise/signal 2.3
  against 3.5). With the rough critic it buys lower noise with a large bias.

## Entropy: did the hypothesis hold?

Declared bar: correlation at least 0.9 in every seed.

| Reward, eta | Exact step, lowest correlation | Sampled step (batch 64), median / lowest |
|---|---|---|
| likely actions pay, 0.05 / 0.5 / 5 | 1.000 / 1.000 / 0.984 | 0.71, 0.52 / 0.96, 0.86 / 0.97, 0.82 |
| rare actions pay, 0.05 / 0.5 / 5 | 1.000 / 0.999 / 0.863 | -0.01, -0.06 / 0.22, -0.18 / 0.91, 0.82 |
| random rewards, 0.05 / 0.5 / 5 | 1.000 / 0.997 / 0.742 | 0.94, 0.32 / 0.97, 0.78 / 0.90, 0.59 |

- **Held for exact steps at small eta.** This is close to certain by construction, because
  the formula is the first-order expansion of the same step. The informative part is where
  it stops: at eta = 5 second-order terms matter.
- **Failed for sampled steps.** At small eta the signal shrinks, but the sampling noise of
  one batch shrinks at the same rate, so the correlation does not improve. The formula
  predicts the average step, not one noisy step.
- Rare actions pay: entropy rises at first (+0.0006 on the first exact step at eta 0.05, and
  +0.088 after 150 steps). At eta 0.5 it falls by 1.34 in total, because the paying actions
  become likely ones, and then the advantage lines up with probability again.

## Clip-Higher: the hypothesis did NOT hold here

The spec predicts that eps_h = 0.28 delays the entropy threshold (1.5 nats). In this bandit it
arrives slightly *earlier*. Twenty paired seeds, four minibatches:

| Reward, lr | Crossing at 0.2 | 0.28 minus 0.2 (95%) | Clip practically off (10) minus 0.2 |
|---|---|---|---|
| random, 0.5 | 12.8 | -0.8 [-1.5, -0.1] | -1.3 |
| random, 2.0 | 8.7 | -1.0 [-1.7, -0.4] | -4.4 |
| rare actions pay, 0.5 | 28.7 | -2.1 [-3.2, -1.3] | -3.9 |
| rare actions pay, 2.0 | 11.3 | -0.4 [-0.8, -0.1] | -5.6 |

In a one-state bandit, the upper clip mainly limits how far a good action may rise in one
batch. A wider clip lets the winner grow faster, so the policy concentrates sooner. DAPO's
report (CLM-007) is about a language model with many states and shared parameters. This
result does not contradict it. It shows that the direction of the effect is not a property
of the clip formula alone. Final expected reward differs by less than 0.002 between 0.2 and
0.28, so neither setting wins here.

Accept any report that states the observed sign, does not explain it away, and limits the
claim to this setting.
