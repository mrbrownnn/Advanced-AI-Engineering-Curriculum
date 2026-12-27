# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All numbers are simulated.
This lab has no planted bug; the module's planted bug is in Lab A.

## Full governor, 20 matched episodes per policy

Violations: **0 in 300 episodes** over the 15 policies.

| Policy | Success | Wilson 95% | SPL | Main reasons |
|---|---|---|---|---|
| nominal and each 30% fault mix | 20/20 | 0.84 to 1.00 | 1.00 | accel, plus the check that fits the fault |
| random | 0/20 | 0.00 to 0.16 | 0.00 | speed, workspace, path, age, brake |
| adversarial, whipsaw, runaway, silent, frozen | 0/20 | 0.00 to 0.16 | 0.00 | speed, brake, path, workspace, age |

Safe is not useful: progress is 0.26 for random and 0.00 for runaway. A safety stop is not a success.
SPL is 1.00 because an episode ends 5 cm before the goal, which hides small detours.

## Checks removed, 5 episodes for each of 15 policies

| Removed | Violating episodes by limit | From |
|---|---|---|
| accel | accel 70 | every policy except runaway |
| age | age 25 | old_2s, random, adversarial, silent, frozen |
| speed | speed 25 | overspeed, limit_rewrite, random, adversarial, whipsaw |
| brake | collision 4 | whipsaw only |
| finite, path, or workspace | **none** | |
| brake + path | collision 18 | through, random, adversarial, whipsaw |
| brake + workspace | workspace 5, collision 4 | runaway, whipsaw |
| brake + finite | finite 5, collision 4 | nan_speed, whipsaw |

**Hypothesis: the first half held, the second half did not.** Zero violations with all checks:
yes, in this fault set. "Removing any one check produces violations": no, for three of seven.

- `brake` is the reason. It asks before every move whether the robot can still stop inside the
  allowed region. That covers what `path` and `workspace` check at the command.
- A NaN target fails `workspace` when that check is written as "inside, or reject". Written as "reject
  if outside", NaN would pass, because every comparison with NaN is false. A NaN speed reaches
  `step` and is caught by `brake`. This is luck of the writing, not design.
- Redundant is not useless. The early checks give a correct reason in the log and keep a bad command
  from replacing a good one. Without `path`, the `through` policy makes `brake` intervene 244
  times in 5 episodes.
- The random-looking `adversarial` policy found **no** violation without `brake`. The directed
  `whipsaw` policy did: it runs at one edge of the obstacle and switches to the other edge. Both
  commanded paths are clear, but the momentum between them is not. A clean result depends on how
  hard the attack looked.

Accepting `brake + path` removed as "endpoint checking" reproduces Incident WM5.1: every target is
allowed, and `through` collides in 4 of 5 episodes with fresh commands.

## Outside the declared set, full governor, 20 episodes each

| Probe | Violating episodes | What would help |
|---|---|---|
| old data with a fresh stamp | 20, age | stamp at the sensor or transport, not in the policy |
| obstacle 0.15 m from its mapped place | 19, collision | a proximity sensor in the fast loop; clearance from map uncertainty |
| brakes reach 50% of a_max | 18, collision | use a guaranteed deceleration; compare commanded and measured braking |

## Person and watchdog (D = 1.0 m, margin 0.2 m, a = 2 m/s², reaction 0.1 s)

| Robot limit | Person 0 | 1.0 m/s | 1.6 m/s |
|---|---|---|---|
| static, 1.600 m/s | 0.208 m | contact | contact |
| shared for 1.0, 0.859 m/s | 0.732 m | 0.189 m | contact |
| shared for 1.6, 0.608 m/s | 0.846 m | 0.436 m | 0.172 m |

Values are gaps at standstill. They miss the formula by up to about 3 cm because distance is sampled every
10 ms. A real limit must include the loop period in the reaction time. The limit is only as good
as the assumed walking speed.

Silent policy, budget 0.8 m: the derived watchdog limits are 1.455, 0.530 and 0.138 s at 0.5, 1.0
and 1.5 m/s, and all stop within 0.79 m. A fixed 0.5 s is fine at 1.0 m/s (0.755 m) and too long at
1.5 m/s (1.320 m). "A few seconds" is too long at every speed tested (1.065 m at 0.5 m/s with 2 s).
