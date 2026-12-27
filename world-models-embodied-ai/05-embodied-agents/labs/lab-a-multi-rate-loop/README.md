# LAB A — A Multi-Rate Loop in Simulation

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons WM5.1 and WM5.2).

## Situation

A robot must stay on top of a moving target. A slow planner looks once, thinks for about
300 ms, and returns a chunk of 25 position setpoints. A 50 Hz action stream plays the
chunk. A 500 Hz joint loop follows the setpoints. You build the action stream, measure how
old each command is when the motor applies it, and find out which loop is worth changing.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/timing.py`: command age, chunk coverage, and the largest chunk for an error budget.
2. `starter/estimate.py`: the scalar Kalman update and a tracker that survives missing frames.
3. `starter/stream.py`: the action stream. It replaces old chunks, holds when a chunk runs
   out, and stops when a command gets too old.
4. `starter/ledger.py`: the dependent variables of one run, and a line fit.

Provided, read them: `world.py` has the target, the planner, and the joint. `sim.py` runs the
loops. The spec says "threads"; here they are events on one simulated clock, so that a
run repeats exactly.

Two settings need care:

- `lead_ms` says when the next inference starts: when this much of the chunk is left.
  With 350 ms you get the ages of the worked example in Lesson WM5.1. With 0 the
  planner waits until the chunk is used up.
- `policy="static"` sends the robot to where the target was. On a conveyor this makes the
  error equal to speed times age **by construction**. `policy="extrapolate"` predicts the motion,
  and `motion="weave"` moves the target back and forth. Those cells can prove the hypothesis wrong.

With `tracker=True` the planner only decides which target to follow. The tracker says where
it is, so the command age is then the age of the tracker's newest measurement.

## BREAK

1. Run `run_spikes.py`. For each fault, say whether the robot held, stopped, or kept
   executing old actions, and for how long.
2. Planted bug: `starter/bugged_stream.py` is the stream the fleet runs today. It moves the
   robot smoothly, and its dashboard shows a healthy command age. The dashboard is wrong.
   Find out where by measuring: `log.chunks` has the capture time of every chunk and
   `log.applied` has the time of every command. Fix it in place. `tests/test_break.py` stays red
   until you do. Run `run_spikes.py` before and after the fix.
3. Set `lead_ms=0` and try three chunk lengths. What happens to the gaps?

## Coverage of the spec

| §06 item | Here | Left for real hardware |
|---|---|---|
| Planner latency, spikes, dropped frames | simulated, spikes independent | your planner's latency trace; real spikes cluster |
| Chunk length, action rate, controller rate, target speed | experiment, one factor at a time | interactions; change `Config` yourself |
| Command age, tracking error, gaps, watchdog stops | measured in the simulator | timestamps from one clock on the robot |
| Robot | point mass on one axis with an acceleration limit | arm dynamics, friction, contact |

## Run

```bash
cd 05-embodied-agents/labs/lab-a-multi-rate-loop
python -m pytest tests -q
python experiments/run_rate_sweep.py      # writes results/<stamp>-rate-sweep/
python experiments/run_spikes.py          # writes results/<stamp>-spikes/
```

## Submit

`report.md`, your `starter/` with the repaired stream, and the `results/` directories you cite.
