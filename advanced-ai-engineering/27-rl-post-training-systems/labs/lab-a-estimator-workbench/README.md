# LAB A — Estimator Workbench: Advantages, Clipping, Aggregation, and Entropy

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 27.1-27.2).

## Situation

A loss is an estimator. Small choices (a baseline, a std, a length weight, a clip) decide
what it estimates. On a real model you can only see a noisy average. Here the policy is so
small that you can list all of its responses, so you can compute the average exactly. You
will say which estimators equal the policy gradient, which only change its length, and
which point somewhere else. Then you will test two claims about entropy.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Work in this order.

1. `starter/estimators.py`: GAE, whitening, group and leave-one-out advantages, the
   clipped loss with its slope, and the weight of a token under five aggregation modes.
2. `starter/enumeration.py`: the exact gradient, and the exact mean and variance of an
   estimator over every possible group.
3. `starter/bandit.py`: entropy, one exact policy gradient step, and the predicted
   entropy change.

Provided: `tiny_policy.py` (15 possible responses, 21 logits) and `bugged_trainer.py`
(a PPO loop for a 50-action bandit that calls your `estimators.py`).

## BREAK

1. Planted bug: `starter/bugged_trainer.py` trains, and its logs look calm. Run
   `run_clip.py` and compare the table with Lesson 27.1: on which minibatches may the
   ratio differ from 1? Find the cause by measurement and fix it in place.
   `tests/test_break.py` stays red until you do. Keep the output from before the repair.
2. In `run_entropy.py`, look at the runs where rare actions pay. Does entropy rise? Does it
   keep rising?
3. Compare one and four minibatches per batch. Where does the first clipped token appear?

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| GAE, group advantages, clip, five aggregation modes | built, with tests from the lesson numbers | |
| Match verl on fixed tensors | rules as the README states them; verl was not run | read the pinned functions and compare, above all the whitening details and how empty responses are counted |
| Entropy and covariance | exact and sampled runs | a real vocabulary with shared parameters |
| Clip fraction by minibatch; eps_h 0.2 and 0.28 | experiment | a language model run |

## Run

```bash
cd 27-rl-post-training-systems/labs/lab-a-estimator-workbench
python -m pytest tests -q
python experiments/run_enumeration.py     # exact, no sampling
python experiments/run_clip.py            # before and after the repair
python experiments/run_entropy.py         # after the repair
```

Each script prints a table and writes `results/<stamp>-<name>/`.

## Submit

`report.md`, your `starter/` with the repaired trainer, and the `results/` directories you cite.
