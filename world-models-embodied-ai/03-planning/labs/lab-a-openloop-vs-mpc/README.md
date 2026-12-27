# LAB A — Open-Loop vs MPC Under a Biased Model

**Hardware**: CPU
**Effort**: 1.75h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons WM3.1 and WM3.2, Incident WM3.1).

## Situation

A team drives a cart and a pendulum with a planner. The planner's model is slightly
wrong, the plant gets pushed, and planning takes time. "Replan at every step" is said to
fix all three. You will find out which of them it fixes, and what it costs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/cem.py`: roll out plans in the model, the CEM update, MPPI weights, and the
   CEM planner.
2. `starter/control.py`: the compute budget, open-loop execution, and the MPC loop with
   warm start, late plans, and a model-error estimate (offset-free MPC).

`starter/plants.py` is provided. Read it first. It has two plants:

- **Cart**: the state is the position and the action moves it, `s' = s + a`. The goal is
  position 1. With the `arrive` objective the planner wants to be at the goal at the end
  of its horizon, as in the worked example. With `track` it pays for the distance at
  every step.
- **Pendulum**: swing up from hanging. The motor is weaker than gravity, so it must first
  swing away from the target. A planner that looks a short way ahead cannot see why.

A model bias is added to every *predicted* step. The real plant never has it. Costs are
"lower is better"; the real return is minus the summed cost on the real plant.

## BREAK

1. **Late plans.** `run_horizon_and_deadline.py` raises the planning time above the
   control period. Compare executing the old plan's first action with executing the
   action the old plan meant for now (`use_age=True`).
2. **No warm start**, and a **long horizon with no terminal value**: same script. For each,
   say what you expected before you read the row.
3. **Planted bug.** `starter/bugged_service.py` is a cart controller that learns its model
   error online. After it was deployed the settled error went down, and the team was
   pleased. It is still wrong. Run it, log it, and compare with what Lesson WM3.1 predicts.
   Fix it in place. `tests/test_break.py` stays red until you do. It uses none of your
   other code, so you can start here if you like.

## Coverage of the spec

| §06 item | Here | Left for a real robot or simulator |
|---|---|---|
| Bias, push, horizon, execution mode | cart experiment | a learned model, whose bias changes with the state |
| Samples, iterations, warm start | pendulum experiment | tuning on your task |
| Real return and final error | toy plants | your task's success measure |
| Latency, median and p99 | measured for NumPy on your CPU | a batched planner on the control computer |
| Planning time against the control period | **simulated**: 0.8 ms per batched step, 50 ms period | measured deadline misses |
| MPPI | weights and their tests | swap it into `plan_cem` and rerun (optional) |

## Run

```bash
cd 03-planning/labs/lab-a-openloop-vs-mpc
python -m pytest tests -q
python experiments/run_bias_and_push.py            # writes results/<stamp>-bias-and-push/
python experiments/run_horizon_and_deadline.py     # writes results/<stamp>-horizon-and-deadline/
```

Each experiment takes 10 to 40 seconds.

## Submit

`report.md`, your `starter/` with the repaired service, and the `results/` directories you cite.
