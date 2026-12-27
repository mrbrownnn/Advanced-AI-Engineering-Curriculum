# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from the reference on toy plants.

## Planted bug

`starter/bugged_service.py` predicts with the *corrected* model, so the residual is only
what the estimate still misses. It then smooths as if the residual were the whole error:
`estimate = (1 - gain) * estimate + gain * residual`. With true error -b the fixed point is
`estimate = -b / 2` for every gain. Half the bias is never removed, and the cart settles at
H * b / 2.

| bias, H | without estimate (H * b) | bugged | fixed |
|---|---|---|---|
| 0.02, 15 | 0.30 | 0.150 (estimate -0.010, residual -0.010) | 0.000 (estimate -0.020, residual 0) |
| 0.02, 30 | 0.60 | 0.300 | 0.000 |
| 0.05, 15 | 0.75 | 0.375 (estimate -0.025) | 0.000 |

Shortest route: log the residual. Once the estimate is right, the residual of the corrected
model must go to 0. Here it stays at half the bias. The error also stays at the same fraction
of H * b for every bias, horizon, and gain, so tuning the gain cannot help.
Fix: `estimate += gain * residual`. Equally good: keep the smoothing, but take the residual
against the uncorrected model. Setting `estimate = residual` is not a fix (the estimate then
alternates between -b and 0), and it also drops the smoothing.

## Experiment 1: cart (80 steps, 5 CEM seeds, mean of the last 20 errors)

| Case | H * b | open loop | MPC | offset-free |
|---|---|---|---|---|
| arrive, H=15, b=0.01 | 0.15 | 0.161 | 0.154 | 0.003 |
| arrive, H=15, b=0.02 | 0.30 | 0.308 | 0.308 | 0.006 |
| arrive, H=15, b=0.05 | 0.75 | 0.753 | 0.749 | 0.007 |
| arrive, H=15, push only | 0 | 0.114 | 0.008 | 0.010 |
| arrive, H=5, b=0.02 | 0.10 | 0.134 | 0.100 | 0.000 |
| arrive, H=30, b=0.02 | 0.60 | 0.599 | 0.645 (0.556 to 0.707) | 0.062 |
| track, H=5, b=0.02 | 0.10 | 0.086 | 0.021 | 0.000 |
| track, H=15, b=0.02 | 0.30 | 0.296 | 0.025 | 0.001 |
| track, H=30, b=0.02 | 0.60 | 0.572 | 0.043 (0.030 to 0.060) | 0.008 |

**Hypothesis, disturbance and bias parts: held for `arrive`. The size H * b did not carry
over to `track`.** The H * b law comes from the objective: a planner that aims at the
end of the horizon spreads the correction over H steps, so its feedback gain is about 1/H.
The `track` planner corrects almost everything at once, and its offset stays near b. The
small rise at H = 30 is inside a wide seed range and is partly search noise in 30 dimensions.
Open loop is slightly above H * b because the effort term makes the planner stop short:
0.014 of error remains even at b = 0.

## Experiment 2: pendulum (real return, 120 steps, 3 CEM seeds)

| H | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| no terminal value | -230.9 | -205.2 | -121.6 | -112.1 | -130.5 |
| no terminal value, bias 0.1 | -225.9 | -203.1 | -226.3 | -154.5 | -177.9 |
| terminal value | -116.5 | | -110.3 | -111.0 | |
| terminal value, bias 0.1 | -120.5 | | -119.1 | -145.3 | |

**Hypothesis, horizon part: held.** Quality stops improving after H = 40.

- H = 5 and 10 never swing up: the reward lies beyond the horizon. A terminal value repairs
  this at H = 5 with a quarter of the model steps of H = 20.
- H = 80 is worse even with a *perfect* model, so model error is not the cause in that row.
  Four times the samples did not help (-130.7), and neither did 16 iterations in a separate
  run (-126 to -143). The likely cause is that CEM's independent noise searches 80 dimensions
  badly. That is a hypothesis; correlated noise or a different optimizer would test it.
- Bias 0.1 at H = 20 fails to swing up. In a separate run, offset-free MPC restored it to
  about -121. The bias changed which plan looked best, not only the final offset.

Late plans at H = 20, assumed 0.8 ms per batched step and a 50 ms period:

| Iterations | planning | on time | late, first action | late, `use_age` |
|---|---|---|---|---|
| 3 | 48 ms | -122.4 | | |
| 4 | 64 ms, 1 late | -121.6 | -149.1 (-160.8 to -125.7) | -125.2 |
| 8 | 128 ms, 2 late | -120.3 | -170.2 | -127.5 |

Three iterations on time beat eight iterations late. `use_age` recovers most of the loss.
It cannot recover a push that happened after the plan's state was read.

Warm start: with one iteration it is essential (-127.4 against -228.2 cold at N = 200).
With four iterations the *cold* start was better (-111.3 against -121.6). The warm start
held the search near an earlier, worse swing. "Warm start always helps" is false here.

Measured latency (NumPy, shared machine): p50 about 2.3 ms at H = 20, I = 4. Learners will see other values.
