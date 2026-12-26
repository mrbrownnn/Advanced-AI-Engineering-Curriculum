# LAB D — Instructor key (synthetic simulator)

Open only after submitting the lab report. No planted code bug; BREAK is the injected
faults.

## Reference results

SRM at threshold 0.001, 20,000 users per arm, 100 seeds. The loss removes the lowest
outcomes from treatment; the true effect is 0.

| loss | alarm rate | mean effect read anyway |
|---:|---:|---:|
| 0 | 0.00 | 0.003 |
| 0.5% | 0.00 | 0.040 |
| 2% | 0.07 | 0.132 |
| 5% | 0.95 | 0.290 |

Daily looks, 14 days, healthy test, 1,000 seeds: any alarm at alpha 0.05 uncorrected
0.222, corrected (alpha/looks) 0.024; at 0.001: 0.009 and 0.001.

CUPED variance ratio is near 1 - c*rho^2 (0.64 at c=1, 0.75 at c=0.7). Power for delta
0.4, sigma 4, 600 seeds: informative covariate n=1,005 → 0.795; coverage 0.7 n=1,175 →
0.793; constant covariate n=1,005 → 0.602 with theta 0.

Sycophantic treatment: approval +0.053, correctness -0.121. Approval only: "ship". With
the correctness guardrail (margin 0.01): "hold".

Shared cache, tau 0.2, kappa -0.3, 60 pools of 100: user-randomized 0.200 (SE 0.032),
pool-randomized -0.107 (SE 0.036). With kappa 0: 0.200 and 0.193.

Novelty: day 0 effect 0.34, falling to about 0.05 to 0.1.

## Verdict on the hypothesis

- CUPED reduction and the power loss at theta = 0 held.
- "Flags injected SRM at the declared threshold" holds only for large enough loss. At 2%
  loss the alarm fires in 7% of runs while the effect is already badly biased. A healthy
  SRM result is not proof of clean data.
- The sycophancy and cache results follow from the simulator's assumptions.

## Expected answers

- The user-randomized test estimates the effect of being treated at a fixed cache load.
  The pool-randomized test estimates the effect of launching to everyone. Here they have
  opposite signs.
- SRM degrees of freedom: this toolkit counts only weighted arms. Lesson 39.5 says the
  pinned tool skips zero-weight arms in the sum but not in the df, which gives a larger p
  when such an arm exists (verify at the pinned commit).
- Bonferroni is conservative. Sequential tests (CLM-026) lose less power.
