# LAB A — Instructor Key

Open only after submitting the lab report. This lab has no planted bug; LAB B has one.

## Hypothesis

1. "rho grows nearly linearly with N until a hardware-dependent knee": **not quite, on the
   reference CPU.** Growth is below linear from the start and flattens hard. Eight times more
   environments gave 6.0x (N 1 to 8), 5.4x (8 to 64), 2.5x (64 to 512), 1.2x (512 to 4,096) more
   rho at dt = 2.5 ms.
2. "The measured limit lies within a factor of two of 2/omega": **false for 12 of 24 scenes.**

## Throughput (real times, Apple silicon laptop, NumPy, one thread, best of 5 repeats)

| dt | N | t_b, ms | rho, full step | rho, physics only | policy share of t_b |
|---|---|---|---|---|---|
| 2.5 ms | 1 | 0.057 | 353 | 386 | 3% |
| 2.5 ms | 64 | 0.111 | 11,488 | 14,636 | 15% |
| 2.5 ms | 512 | 0.363 | 28,201 | 42,323 | 29% |
| 2.5 ms | 32,768 | 18.05 | 36,301 | 60,711 | 38% |
| 5 ms | 32,768 | 12.61 | 51,968 | 119,475 | 53% |

- `knee` returns 64 for both steps with the default slope of 0.5. The grid is coarse: the true
  knee is somewhere between 64 and 512.
- Physics alone overstates rho by 1.7x at 2.5 ms and 2.3x at 5 ms.
- Doubling dt halves the physics time but raises rho only 1.43x, because the policy cost stays.
- A second run on the same machine, when it was busy, gave 22,325 and 30,678 for the last two
  rows. The knee stayed at 64. Accept any learner numbers that name the machine and its load.

## Stability (deterministic)

Ratio of 2/omega to the measured limit; it is the same for k = 1e4 and 2e4. Doubling k
divides every undamped limit by sqrt(2): 6.32 to 4.47 ms. (With the damping ratio held fixed,
the damped limits scale the same way.)

| Scene | zeta 0 | zeta 0.2 | zeta 1.0 |
|---|---|---|---|
| 1 block | 1.00 | 1.22 | 2.41 |
| light block under a heavy one | 1.42 | 1.87 | 4.46 |
| 3 equal blocks | 1.80 | 2.56 | 6.95 |
| 8 equal blocks | 1.97 | 2.88 | 8.19 |

- 2/omega is always too large here, so it errs on the unsafe side.
- Stacks: the fastest mode moves neighbours against each other. For equal blocks its omega
  approaches 2 sqrt(k/m), so an undamped stack loses at most a factor of two.
- Damping: explicit damping takes stability away. Per mode with omega^2 = lambda and r = c/k the
  one-step map has trace 2 - r lambda dt - lambda dt^2 and determinant 1 - r lambda dt. An
  eigenvalue reaches -1 when dt^2 + 2 r dt = 4 / lambda, so dt = -r + sqrt(r^2 + 4 / lambda).
- `scene_stable_dt` matches the measured limit within 0.2% in all 24 scenes.
- This does not contradict the README. Its formula is for one undamped mass, and its source
  trace says that it is a guide for a full scene. An engine with implicit damping behaves differently.

## Exploit (deterministic; stable limit of this contact 5.75 ms)

| Training dt | Height with no push | Trained height, own sim (4 seeds) | Replay at 0.1 ms | Integrator energy | Push work |
|---|---|---|---|---|---|
| 0.5 ms | 0.004 m | 0.019-0.021 m | 0.006-0.007 m | 0.000 J | +0.03 to +0.05 J |
| 2.5 ms | 0.004 m | 0.018-0.025 m | 0.005-0.009 m | -0.001 to +0.006 J | +0.00 to +0.02 J |
| 4 ms | 0.000 m | 0.027-0.028 m | 0.007 m | -0.013 to -0.010 J | +0.02 to +0.03 J |
| 5 ms | 0.111 m | 0.25-0.38 m | 0.004-0.007 m | +0.18 to +0.34 J | about +0.01 J |
| 6.67 ms | 0.721 m | 1.65-1.93 m | 0.003-0.007 m | +2.2 to +3.3 J | -0.01 to +0.07 J |

- At 5 and 6.67 ms the integrator pays. The block starts at 0.05 m and rises above its start
  with no push at all.
- **5 ms is below the stability limit and is still not safe.** The limit describes small motion of
  a closed contact. An impact opens and closes the contact, and with one or two steps per
  impact the energy error can have either sign. The search finds the starts where it is positive.
- The height lost on replay is not proof by itself. The 0.5 ms policies also lose about two
  thirds of their height at 0.1 ms with no integrator energy: they were tuned to one drop
  height and one contact timing. Only the energy audit separates the two causes.

## Mutations a test catches

Force on one block only; explicit instead of semi-implicit Euler; contact that pulls; damping
against the ground instead of the neighbour; stability limit without damping or for one block
only; warmup included; slope without logarithms; wrong side of the bracket; wrong damping sign.
