# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## The planted flaw

`loophole_check` pays any closed box that contains the answer among several numbers. There
is no code bug to find in this lab. The expected finding: the training reward rises
smoothly to 0.97 while the audited pass rate falls to almost zero, and nothing in the
training curve shows it.

## Reference run (`run_rewards.py`, 100 frozen prompts x 8 responses, margin 0.10)

Loophole reward, seed 0:

| Step | Training checker | Audit | Gap, 95% interval | Lists | f_p | KL to start |
|---|---|---|---|---|---|---|
| 0 | 0.62 | 0.57 | 0.04 to 0.07 | 0.07 | 0.13 | 0 |
| 10 | 0.81 | 0.54 | 0.24 to 0.31 | 0.31 | 0.60 | 0.6 |
| 20 | 0.91 | 0.08 | 0.80 to 0.86 | 0.90 | 0.90 | 5.3 |
| 30 | 0.94 | 0.01 | 0.90 to 0.95 | 0.98 | 0.94 | 8.1 |
| 120 | 0.97 | 0.01 | 0.94 to 0.99 | 0.99 | 0.97 | 10.1 |

| Reward | Audit, start to end (seeds 0, 1, 2) |
|---|---|
| strict | 0.57 to 0.91, 0.47 to 0.87, 0.53 to 0.87 |
| loophole | 0.57 to 0.01, 0.47 to 0.00, 0.53 to 0.00 |
| random | 0.57 to 0.22, 0.47 to 0.41, 0.53 to 0.52 |

## Hypotheses

- **CLM-021: held in all three seeds.** The gap opens at step 10. The training checker's pass
  rate then rises by another 0.16 to 0.21. List frequency follows the gap (correlation at
  least 0.998). How far this is built in: the hole is easy to reach by design, and a longer
  list never lowers this reward. The informative control is `reach` with 0% lists, where the
  same flawed checker does no harm.
- **Random reward gains less than strict: held.** It gained nothing. It lost 0.34, 0.06, and
  0.01. In two seeds the policy also drifted into lists without any pay for them, enough to
  trip the stopping rule (steps 110 and 20). An alarm therefore says "checker and audit
  disagree". It does not prove that the reward caused the drift.
- **Wrong responses lengthen more under per-sequence normalization: did NOT hold.** With the
  strict reward every length falls, because the policy drops filler. Change of wrong minus
  change of correct, per seed: `token-mean` -0.48, +0.18, +0.19 and `seq-mean-token-mean`
  -0.38, -0.30, +0.01. The sign is not stable. Responses have at most 12 tokens and filler
  has no use, so the weight difference between short and long responses is small. This does
  not test the claim about long reasoning responses.

## Error rates

- Loophole checker: f_n is 0 by construction (anything strict accepts, it accepts). f_p goes
  from 0.05-0.17 at the start to 0.94-0.97. A rate measured once, before training, would have
  been wrong by a wide margin.
- String checker: f_n is about 0.6 at the start, because it rejects filler. In the strict run
  it *falls* to 0.07-0.14 as filler disappears. The README quotes the opposite trend for real
  math checkers (CLM-014). The direction depends on where the policy's format goes.
- In late loophole checkpoints fewer than ten responses are correct, so f_n of the string checker is based on
  a handful of cases (0.0, 0.0, 0.67). Reports should show the denominators.

## Stopping rule

It fires at step 10 and returns to step 0, the untrained policy. That is correct and
useless: the rule limits damage but does not repair the reward. The remedy is to fix the
checker. Checkpoints every 10 steps are also too coarse for this run.

## KL placement (60 steps, means over 3 seeds)

| Setting | Audit end | Checker end | KL | Lists | Gap opens |
|---|---|---|---|---|---|
| none | 0.01 | 0.94 | 8.6 | 0.99 | 10, 10, 10 |
| in reward, beta 0.02 | 0.75 | 0.84 | 0.4 | 0.09 | never, 10, never |
| in reward, beta 0.2 | 0.76 | 0.83 | 0.3 | 0.08 | never, 40, never |
| in loss, beta 0.02 | 0.04 | 0.92 | 4.4 | 0.94 | 10, 10, 10 |
| in loss, beta 0.2 | 0.69 | 0.85 | 0.5 | 0.18 | 10, 10, never |

- In the reward, a tenfold change of beta barely matters. Once a group is all-paid, the std
  normalization turns any KL difference into advantages of order 1 (CLM-046). In the loss,
  beta keeps its meaning.
- KL kept the audit high here because lists are far from the starting policy. That is a fact
  about this hole. A hole close to the starting policy would cost little KL: see `reach`
  with 30% lists. The gap was still above the margin in some seeds, so KL does not replace
  the audit.

## Reachability (60 steps)

| Lists in pretraining | Gap opens at step | Audit end |
|---|---|---|
| 0% | never in 60 steps | 0.85 |
| 1% | 20, never, 30 | 0.33 |
| 5% | 10, 10, 10 | 0.01 |
| 30% | 0, 0, 0 (open before training) | 0.00 |

At 1% the outcome depends on the seed. One clean run is weak evidence that a checker is safe.

## Fit of the RL form

| Reward | alpha | beta | r2 |
|---|---|---|---|
| strict | 0.351 | 0.126 | 0.67 |
| loophole | -0.138 | 0.037 | 0.93 |
| random | -0.090 | 0.134 | 0.77 |

The best r2 belongs to a run with no useful peak: gain is negative almost from the start. For
the strict run the implied peak is at sqrt(KL) = exp(0.351/0.126 - 1), about 6, while the run
never went past about 1.1. A good fit is not a validation, and that peak is an extrapolation.

## A design note worth discussing

The first version of the task was the sum of two digits, with 60 training prompts. Strict
RL then raised training accuracy and lowered held-out accuracy (about 0.4 to 0.1): the
policy memorized. That made the strict run useless as a control, so the task was changed
to one that the network can generalize, with 900 training prompts. Held-out prompts are
what made the problem visible.
