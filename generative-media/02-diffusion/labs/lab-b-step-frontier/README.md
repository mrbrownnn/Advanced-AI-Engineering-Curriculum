# LAB B — Sampler Step-Count Frontier

**Hardware**: CPU
**Effort**: 1.25h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson GM2.3).

## Situation

Cost per sample is the number of network calls (NFE) times the cost of one call. Somebody
asks for fewer steps. You need a curve of quality against NFE, a rule that picks a step
count from it, and proof that the sampler in your service is the one you think it is.

This lab imports **your LAB A code** (`schedules.py`, `targets.py`, `objective.py`,
`distance.py`, and the provided `toy.py` and `network.py`). Finish LAB A first. If a test
fails inside one of those files, go back to LAB A's tests.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. Predict the
smallest acceptable step count for three trained networks: linear schedule with
epsilon-prediction, cosine with epsilon, and cosine with v. Do it for eta 0 and eta 1.

## What to build

1. `starter/samplers.py`: three timestep spacings, the DDIM update with eta, and the chain.
2. `starter/frontier.py`: a paired interval over seeds, and the rule that picks a step count.

Timesteps are 0-based here, as in the diffusers source trace of §05. The README's Knowledge
Check uses 1-based numbers, so its 981 is index 980. For `linspace` with one step, this lab
asks for the noisiest index; check what your own library does in that corner.

"DDPM" below 1,000 steps means the same update with eta = 1 on a subsequence.

## Read the measurements

`run_frontier.py` uses trained networks and compares each step count with the same sampler
at 1,000 steps, seed by seed. `run_spacing.py` uses the perfect denoiser, so all error above
the noise floor (about 0.025) comes from the sampler. When the two disagree, ask what a
small network error is multiplied by on the first move (Lesson GM2.2, error amplification).

A step count can be "as good as 1,000 steps" while 1,000 steps are bad. Always read the
absolute distance beside the difference.

## BREAK

1. Planted bug: `starter/bugged_sampler.py` is the stochastic sampler of a service. It
   agrees with your eta = 1 sampler over the full 1,000 steps. With fewer steps it does not.
   Get `samplers.py` right first. Then find the bug by measuring: compare single moves of
   different length. Fix it in place. `tests/test_break.py` stays red until you do.
2. `leading` spacing never visits the noisiest step. In `run_spacing.py`, does that hurt here?
   Look at the signal amplitude at the first step before you explain the result.
3. Very few steps: which way does the spread go, and which images would that resemble?
4. The last printed line compares 20 with 50 steps, once with shared starting noise and once
   with separate noise. How many more seeds would the separate design need?

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Sampler, step count, eta, spacing | experiments 1 and 2 | the same grid on a small pretrained pixel-space checkpoint (optional in §06) |
| Quality metric | toy distribution distance | a small-sample image metric, labelled as not comparable to published numbers |
| Latency per sample | CPU time of a tiny MLP, batch of 2,000 points | device time with synchronization, at your batch size |
| Seed-to-seed spread, paired seeds | 4 to 24 sampling seeds | prompts and training runs as further units |

## Run

```bash
cd 02-diffusion/labs/lab-b-step-frontier
python -m pytest tests -q
python experiments/run_frontier.py     # writes results/<stamp>-frontier/, under a minute
python experiments/run_spacing.py      # writes results/<stamp>-spacing/
```

## Submit

`report.md`, your `starter/` with the repaired sampler, and the `results/` directories you cite.
