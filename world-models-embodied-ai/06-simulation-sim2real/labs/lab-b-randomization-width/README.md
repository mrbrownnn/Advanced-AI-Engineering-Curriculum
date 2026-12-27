# LAB B — Randomization Width Against a Held-Out Pseudo-Real Simulator

**Hardware**: CPU
**Effort**: 1.75h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons WM6.2-WM6.4, Incident WM6.1).

## Situation

A motor pushes a block along a table and must stop it on a mark within 2 cm. You train a small
policy in simulation. "Reality" has more friction, a heavier block, sensor noise, and two control
periods of delay. You decide what to randomize and how widely, and you say how much the evidence supports.

**Limitation, to repeat in your report:** "reality" here is the same simulator with other
parameters (`sim.PSEUDO_REAL`). This tests the method. It is not evidence about any robot.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/evidence.py`: the Wilson interval, the number of trials, the phase lag, and two
   measurements from a push log: the delay, and then friction and mass by least squares.
2. `starter/randomize.py`: the parameter sampler, a coverage check, the worked example on narrow
   and wide ranges, and the training loop for the domain-randomization objective.

Provided, read it: `sim.py` has the task, the policy (four numbers), and the push log.
The training loop is a cross-entropy search: draw candidates, score them, refit a normal
distribution to the best ones, repeat. It needs no gradients.

## BREAK

1. Planted bug: `starter/bugged_actuator.py` is the actuator channel of a second simulator. It
   runs, it clips, and it logs its settings. Measure it with `run_delay_audit.py`, find the cause,
   and fix it in place. `tests/test_break.py` stays red until you do. Then explain what the bug
   would do to a team that says "we randomized latency from 0 to 60 ms".
2. `run_transfer.py` moves friction to 0.8, outside every trained range. Who still succeeds, and why?
3. It also lowers the force limit to 9 N, which no regime ever randomized. Did leaving the
   range predict failure?

## Coverage of the spec

| §06 item | Here | Left for a real setup |
|---|---|---|
| None, narrow, wide; latency in or out | 2 x 2 design plus "none", 8 training seeds | your robot's parameters and a neural policy |
| Pseudo-real configuration | one held-out setting, plus one factor at a time | a second engine, or 20+ real trials |
| Success with Wilson intervals, return | per policy, in `raw.jsonl` | the same table for real trials |
| Conservativeness | peak speed and direction changes ("swings") | video or motor telemetry |
| System identification (Lesson WM6.4) | one 8 s log, used for the "identified" regime | logs from your robot |

"Wide" widens friction and mass together. To isolate friction alone, add a regime yourself.
"wide + latency, 4x" has the same ranges and four times the training data.

## Run

```bash
cd 06-simulation-sim2real/labs/lab-b-randomization-width
python -m pytest tests -q
python experiments/run_delay_audit.py
python experiments/run_transfer.py      # about 25 s
```

## Submit

`report.md`, your `starter/` with the repaired channel, and the `results/` directories you cite.
