# LAB B — Imagined Versus Real Return

**Hardware**: CPU
**Effort**: 1.25h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson WM2.4, Incident WM2.1). Needs CPU `torch`.

## Situation

A policy trained in imagination reports a return that the model promised. The environment
may pay something else. You will write the actor-critic targets and losses, train policies
inside a small learned model, and measure the gap from matched start states. Then you will
find where in an episode, and where in the arena, the model and reality part.

The arena (`starter/arena.py`) has two versions. In "goal" the best place lies in the middle.
In "pit" the reward rises towards a corner that hides a penalty, and early data rarely reaches
that corner. The pit is a trap built on purpose: it makes exploitation possible, but does not decide
when it happens. "goal" is the control without a trap.

The model works directly on the 2-D position, so there is no representation error. What is
left is dynamics error, reward error, and exploitation (§03).

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.
Predict the sign of the gap, not only its size.

## What to build

1. `starter/behavior.py`: the rollout, lambda-returns, the return scale, and the two losses.
2. `starter/gap.py`: matched returns, replay of recorded actions, the first divergence, and
   the share of steps in a region.

Provided, read them: `arena.py`, `nets.py` (several independent members train at once; a
member is one repeat), and `loop.py` (the training loop and its `Config`).

## Read the numbers correctly

- The gap is imagined minus real return over the same 30 steps for every setting. Training horizon H
  is not the evaluation length. A sum over more steps would grow even if the model were equally wrong.
- "offline": all real data comes first, from a random policy. `--online`: the current policy
  collects new data every round. Both use the same number of real steps.
- `updates` counts model updates and actor-critic updates per round. The train ratio is printed.
  It also grows with H and falls with more data. Say which one you changed.
- The mean gap hides the shape. Read the list by member and the count above 5.

## BREAK

1. `run_bias.py` adds a constant reward error in the upper right corner of the "goal" world.
   Before you run it, use the reward formula to compute the smallest error that makes the
   corner better than the goal. Then compare with the visits you measure.
2. Work through Incident WM2.1 on your own "pit" runs: compare the corner's share of the replay data with
   the policy's visits, and find the first divergence of the failed episodes.
3. Improve one thing and remeasure: an online run, a shorter horizon, fewer updates, or a
   penalty where members of the model disagree (you would have to write that one).

The planted bug of this module is in LAB A.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Horizon, lambda, train ratio, amount of real data | experiment 1, `--factor` | a joint sweep |
| Replay buffer | grows without limit | a fixed capacity that drops old data |
| Real return over 10 episodes, matched imagined return, gap | per member | stochastic environments, more episodes |
| First divergence on failed episodes | experiment 1 | the same with a learned latent state |
| Reward-head bias in a region | experiment 2 | a bias found in your own model |
| Learned latent, continue head, critic target network | not covered | Dreamer-style agent on images |

## Run

```bash
cd 02-latent-world-models/labs/lab-b-imagined-vs-real
python -m pytest tests -q
python experiments/run_gap.py                      # horizon, "pit", offline; under 1 minute
python experiments/run_gap.py --factor updates     # also: data, lambda
python experiments/run_gap.py --factor updates --online
python experiments/run_gap.py --world goal
python experiments/run_bias.py
```

Exploitation strikes some members and not others. For the numbers you report, use `--members 32`.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
