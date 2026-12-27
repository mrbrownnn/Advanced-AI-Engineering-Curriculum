# LAB A — Throughput and Stability Sweep

**Hardware**: CPU
**Effort**: 1.25h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson WM6.1).

## Situation

You must choose the number of environments `N` and the physics step `dt` for a training run.
More environments give more robot-seconds per second, up to a point. A larger `dt` does too,
until the contacts stop behaving like physics. You will build the inner loop of a small
batched simulator, time it honestly, find where it becomes unstable, and check whether a
trained policy profits from the error.

The scene is a stack of blocks that touch through stiff springs and dampers, in one dimension.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/contact.py`: contact forces, one semi-implicit Euler step for a batch, and the
   stability limit of a whole resting stack.
2. `starter/sweep.py`: decimation, the ratio rho, a stage timer, the knee, the search for the
   instability timestep, and an energy audit.

Provided, read it: `scene.py` has the batched scene, a small fixed policy network, the
resting-object test, and a hopper that can be trained.

**Derivation you need.** Lesson WM6.1 gives the limit for one mass, one spring, no damping.
For a stack, write the closed-contact forces as `-K z`. Scale by the masses; each eigenvalue
is the `omega^2` of one mode. For the damping, the contact damper is `c / k` times the spring,
so every mode keeps its own 2x2 update. Repeat steps 1-4 of the lesson with the extra term
and look for the `dt` at which an eigenvalue reaches -1.

## BREAK

1. `run_stability.py` doubles the contact stiffness and passes the limit. By what factor does the
   limit move? Then look at the stacks and the damped contacts: is `2 / omega` still a safe guide?
2. `run_exploit.py` trains a hopper at five values of `dt` and replays each policy at a fine step.
   For each row, name who paid for the height: the push, or the integrator?
3. Look at `dt = 5 ms`. It is below the stability limit that the script prints. Is it safe to train there?

This lab has no planted bug. LAB B has one.

## Coverage of the spec

| §06 item | Here | Left for a real simulator |
|---|---|---|
| `N`, `dt`, policy in or out of the timed step | measured, NumPy on your CPU | the same table for MuJoCo, MJX, Brax or Isaac Lab, on your GPU |
| `t_b` per stage | measured | add device synchronization before each clock reading |
| Contact stiffness, energy drift, explosion | exact limit and simulation | the engine's own contact settings, with its integrator recorded |
| Policy that exploits the step | toy hopper, energy audit | your task, replayed at a smaller `dt` |

The knee is a property of the hardware and the code. Report yours, with the machine named.

## Run

```bash
cd 06-simulation-sim2real/labs/lab-a-throughput-stability
python -m pytest tests -q
python experiments/run_throughput.py    # real times; close other programs first
python experiments/run_stability.py     # about 15 s
python experiments/run_exploit.py       # about 10 s
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
