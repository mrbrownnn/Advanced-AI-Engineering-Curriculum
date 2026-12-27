# LAB B — Safety Governor Under an Untrusted Policy

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons WM5.3 and WM5.4,
Incident WM5.1).

## Situation

A disc-shaped robot moves in a 4 m square with a round obstacle in the middle. A policy
sends target points ten times per second. You must assume that the policy can send
anything, or nothing. You build the governor that sits between the policy and the drive.
A separate monitor judges the true motion against six limits: finite velocity, speed,
acceleration, workspace, collision, and command age.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. Say for each of
the seven checks what you expect to break when only that check is removed.

## What to build

1. `starter/limits.py`: stopping distance, separation, the speed limit with and without a
   walking person, and the watchdog limit.
2. `starter/governor.py`: `submit` accepts or rejects a command. `step` runs every 10 ms and
   turns the accepted command into a velocity that is safe to execute.
3. `starter/scores.py`: SPL and the Wilson interval.

Provided, read it: `arena.py` has the scene, the policies, the monitor, and the simulator.
The governor must take its limits from `Scene`, never from a command.

## The declared fault set

- 30% of commands replaced: NaN target, NaN speed, target outside, target behind the
  obstacle, reversal, too much speed, two-second-old command, and an attempt to rewrite the limits.
- Policy fully replaced: random, adversarial, whipsaw, runaway, silent, frozen.

"Zero violations" is a claim about this list, in this scene, and nothing else.

## BREAK

1. Run `run_faults.py`. It removes one check at a time, then some pairs. Which single checks are
   not needed for zero violations? Explain who caught the fault instead.
2. The pair `brake + path` leaves only an endpoint check, as in Incident WM5.1. Which
   policies now hit the obstacle, although every accepted target is allowed?
3. The last part of `run_faults.py` leaves the declared set: old data with a fresh stamp, a
   wrong map, weak brakes. Which of these could a better governor detect, and with what signal?
4. Run `run_limits.py`. A person walks toward the robot. Compare the static and the shared speed
   limit, also for a person who is faster than assumed.
5. Break the governor yourself: write one more policy in `Policy.__call__`, and report what it found.

This lab has no hidden bug to find. Lab A has the module's planted one.

## Coverage of the spec

| §06 item | Here | Left for real hardware |
|---|---|---|
| Policy type, enabled checks, injected faults | experiment | faults from your own logs |
| Watchdog limit | derived, then tested with a silent policy | measured actuator and detection delay |
| Violations, collisions, reasons, progress | monitor and counters | an independent sensor as monitor |
| Person approaching | head-on, constant speed, one axis | other directions, several people, missed detections |
| Residual risks | three probes | sensor failure, slip, payload, arm geometry, hardware e-stop |

No value here comes from a safety standard.

## Run

```bash
cd 05-embodied-agents/labs/lab-b-safety-governor
python -m pytest tests -q
python experiments/run_faults.py       # writes results/<stamp>-faults/
python experiments/run_limits.py       # writes results/<stamp>-limits/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
