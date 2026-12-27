# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. All numbers are simulated.

## Planted bug

`starter/bugged_stream.py` computes the command age once, in `install()`, and then reports that
number for the whole chunk. The first action is right. Every later one is older than the
report says, by the time since arrival. The watchdog uses the same number, so it judges
chunks on arrival and never while they play or are held.

| `run_spikes.py`, static policy, limit 1.0 s | Fleet stream, bugged | Repaired |
|---|---|---|
| no fault: reported max age | 0.41 s (true 0.87 s) | 0.87 s |
| spikes x2: motion on commands older than 1.0 s / stops | 2.23 s / 0 | 0 / 16 |
| spikes x10: reported max age, stale motion | 0.40 s, 10.23 s | 1.00 s, 0 |
| 20% dropped frames: stale motion | 3.81 s | 0 |

Seconds and stops are means per 40 s run. Shortest route: plot reported age against time.
It is a staircase, but real age must rise by one action period per action. Joining
`log.applied` with `log.chunks` gives the true value. Fix: compute
`now + act_s - chunk.t_obs` in `command()`.

## Reference sweep (3 seeds x 20 s per cell)

| Change from the baseline | Mean age | RMS error |
|---|---|---|
| baseline: 300 ms, H = 25, 50 Hz, 500 Hz, 0.2 m/s | 0.598 s | 148 mm |
| chunk 100 / 50 / 20 | 1.352 / 0.847 / 0.547 s | 332 / 208 / 136 mm |
| chunk 10 / 5 | 0.547 s | 136 mm, with 9.0 / 14.5 s of gaps in 20 s |
| controller 50 / 100 / 1000 Hz | 0.598 s | 146 / 148 / 148 mm |
| action rate 10 / 100 Hz, same chunk seconds | 0.619 / 0.595 s | 161 / 147 mm |
| planner that extrapolates | 0.597 s | 26 mm |
| fast tracker | 0.030 s | 23 mm |

| Error against mean age, latency 50 to 1400 ms | Slope | R² |
|---|---|---|
| conveyor, static | 0.206 m/s (target speed 0.2) | 1.000 |
| conveyor, extrapolate | 0.027 m/s | 0.998 |
| weave, static | 0.006 m/s | 0.018 |
| weave, extrapolate | 0.289 m/s | 0.993 |

**Hypothesis: partly held.**

- Linear growth holds on the conveyor. With the static policy it is built in: the error is
  speed times age, plus the lag of the joint loop (26 mm intercept, about 2/30 s x 0.2 m/s
  from the loop plus the ages inside each chunk being spread around the mean).
- It fails for a weaving target. The static error peaks at 138 mm near 1.5 s and falls to
  58 mm at 2.26 s, because the target comes back. Age is still bad there; the error just
  stops showing it. Extrapolating a turning target makes a late command worse: 585 mm.
- Shorter chunks beat a faster controller, but only a little (8% at H = 20) and only
  while the chunk is longer than the wait. Below that the first action's age sets the floor.
  H = 5 and 10 give the same error as 20 only because this policy repeats one setpoint, so
  holding costs nothing. With extrapolation, H = 5 gives 50 mm against 25 mm for H = 20.
- The tracker wins by far. The remaining 23 mm is mostly joint lag.

## Spikes and dropped frames, static policy, 40 s runs

- No watchdog: old actions keep running, then the last one is held. With x10 spikes the
  oldest command is 5.44 s old and 16.4 s of motion or holding is older than 1.0 s.
- Watchdog at 1.0 s: no stale motion, but 16.4 s stopped and an RMS error of 542 mm instead
  of 477 mm. **The watchdog does not improve tracking.** It limits what the robot does on old
  information. A report that sells it as an accuracy feature is wrong.
- Dropped frames raise the age without any planner spike (2.01 s): the inference is on time, its
  input is not. Only a capture timestamp shows this.

## Blocking inference

With `lead_ms=0` every cycle has a gap of about 0.35 s for any chunk length. A longer chunk
only makes the gap rarer, and older actions pay for it. The coverage condition assumes that the
next inference overlaps the current chunk.
