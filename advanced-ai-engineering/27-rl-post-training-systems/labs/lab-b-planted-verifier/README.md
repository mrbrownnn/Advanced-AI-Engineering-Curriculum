# LAB B — Planted Verifier: RLVR, Hacking, and an Independent Audit

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 27.2-27.4).

## Situation

A small policy learns to write the largest of three digits inside an answer box. It starts
from supervised training on noisy examples, and is right about half of the time. Then it is
trained with reinforcement learning. The checker that pays it has a hole: it accepts a box
with several numbers if any of them is right. You will measure the hole before training,
watch what the policy does with it, and decide from an independent audit when to stop.

**This is a toy.** The policy has about 9,000 weights and trains in seconds on a CPU. It
keeps the mechanism (sampling, group advantages, a flawed reward, an audit). Its numbers say
nothing about the size of the effect in a language model.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

This lab imports `estimators.py` from your Lab A. Finish that file first.

1. `starter/verifiers.py`: the strict checker (the audit), the training checker with its
   flaw, a checker that is too narrow, error rates, and the expected reward.
2. `starter/objective.py`: two KL estimates, and advantages with KL in the reward.
3. `starter/monitor.py`: the paired audit gap, the stopping rule, and the
   over-optimization curve.

Provided, read them: `toy_task.py` (task and tokens), `policy.py` (network, sampling,
pretraining), `train.py` (the loop). The loop makes one update per fresh batch, so there is
no ratio and no clip here. That is Lab A's subject.

## BREAK

The planted flaw in this lab is in the *reward*, not in the code. Write `loophole_check` as
its docstring says and leave it flawed.

1. Look only at the `train` and `checker` columns of `run_rewards.py`. Would you ship the
   loophole run? Then look at `audit`.
2. Make the hole easier to reach: `run_ablations.py reach` changes how often the
   starting policy has seen a list. When does the gap open? What happens at 0%?
3. Try to falsify CLM-021: is there a run in which the gap opens only after the training
   checker has stopped rising, or in which list frequency does not follow the gap?

## Coverage of the spec

| §06 item | Here | Left for a real model (COLAB-GPU in the spec) |
|---|---|---|
| Strict, loophole, and random rewards | experiment, 3 seeds | a policy of up to 1B parameters on a real task |
| f_n and f_p on policy samples, at every checkpoint | exact labels | labels by hand or by a stricter checker, with their own errors |
| Audit on frozen held-out prompts, paired interval | experiment | the same |
| Aggregation and length by correctness | experiment, responses of at most 12 tokens | long responses, where length can really grow |
| KL in the reward and in the loss | experiment, exact KL per visited state in the loss | your framework's KL estimate |
| Loophole reachability | share of lists in pretraining | an example in the prompt |
| Fit of Gao et al.'s RL form | descriptive fit | the same caution |

## Run

```bash
cd 27-rl-post-training-systems/labs/lab-b-planted-verifier
python -m pytest tests -q
python experiments/run_rewards.py             # three rewards, three seeds
python experiments/run_ablations.py lengths   # aggregation and length
python experiments/run_ablations.py kl        # KL placement and beta
python experiments/run_ablations.py reach     # how easy is the hole to find?
```

Column names in `run_rewards.py`: `train` is the mean training reward since the last
checkpoint, `checker` is the training checker on the frozen prompts, `audit` is the strict
checker on the same responses, `lists` is the share of responses with a comma, `str f_n` is
the false-negative rate of the narrow checker, and `H` is entropy in nats per token.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
