# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_actuator.py` moves its delay line in `tick()`, once per **physics step**. The
delay is given in **control periods**. The real delay is therefore `delay * dt`, too short by
the decimation factor. The log multiplies by the control period, so it shows the intended value.

| Physics steps per period | Logged | Expected lag at 2 Hz | Measured lag | Measured delay |
|---|---|---|---|---|
| 1 | 40 ms | 28.8 deg | 28.8 deg | 40 ms |
| 4 | 40 ms | 28.8 deg | 7.2 deg | 10 ms |
| 10 | 40 ms | 28.8 deg | 2.9 deg | 4 ms |

With one physics step per period the bug is invisible, which is how a simple unit test
misses it. Fix: advance the line in `command()` and hold the output between commands.

What it does to a team (author's side run, 8 seeds, training with every latency divided by 4):
the "wide + latency" policies reach 1.00 success in their own simulator and 0.49 over the same
ranges with the true delay. Policies trained with the true delay reach 0.86 there. On the one
pseudo-real setting the two are close (0.80 against 0.76 mean, both with a wide seed range), so
that single held-out point would not have exposed the bug. Measuring the delay does.

## Reference run (sim-to-sim; 8 training seeds, 100 episodes per policy and case)

Mean success, with the range over training seeds:

| Regime | Own training range | Nominal | Pseudo-real | Friction 0.8 | Force limit 9 N |
|---|---|---|---|---|---|
| none | 1.00 | 1.00 | 0.00 | 0.75 (0.00-1.00) | 0.93 (0.49-1.00) |
| narrow | 1.00 | 1.00 | 0.00 | 0.89 (0.18-1.00) | 0.99 (0.90-1.00) |
| wide | 1.00 | 1.00 | 0.00 | 0.86 (0.22-1.00) | 0.99 (0.95-1.00) |
| narrow + latency | 0.99 | 1.00 | 0.99 (0.97-1.00) | 0.00 | 0.68 (0.40-0.87) |
| wide + latency | 0.81 | 1.00 | 0.76 (0.46-0.98) | 0.00 | 1.00 |
| wide + latency, 4x | 0.84 | 1.00 | 0.88 (0.65-1.00) | 0.15 (0.00-0.66) | 1.00 |
| identified | 1.00 | 1.00 | 1.00 | 0.21 (0.00-0.80) | 1.00 |

The columns "Friction 0.8" and "Force limit 9 N" change one value of the pseudo-real setting.

## Hypothesis

- "Wide has the best pseudo-real success": **false here.** Narrow + latency (0.99) beats wide +
  latency (0.76), although friction and mass of the pseudo-real setting are outside the narrow range.
- "Wide has the lowest nominal success": **not shown.** Every regime has 1.00, a ceiling. The return
  shows a small cost, but of latency coverage, not width: 0.92 without latency, 0.90 with it.
- "Latency matters more than widening friction": **held, strongly.** Without latency all 24
  policies score 0 of 100, whatever the width. "Only latency" already gives 0; "only
  friction", "only mass" and "only noise" give 1.00. This is a statement about this task and
  these values: the pseudo-real friction (0.45) is mild, and the choice of values decides the ranking.

## Points to look for in a report

- **Width against training effort.** With four times the training data, wide + latency rises from
  0.76 to 0.88. A side run with 12 times the data gave 0.95. Part of the cost of width is
  therefore an under-trained policy, not a limit of the objective. The policy also has only four
  numbers and no memory, so it cannot infer the latency and adapt.
- **Unit of analysis.** Seeds 0 and 1 of wide + latency score 46 and 98 of 100, with Wilson intervals
  [0.37, 0.56] and [0.93, 0.99]. Pooling 800 episodes into one interval would hide this. For
  a claim about a regime, n is 8 trained policies.
- **Conservativeness.** Peak speed on nominal falls from 2.84 m/s (none) to 1.82 (narrow + latency).
  Latency coverage causes most of it. "Swings" at noise 1.0 mostly counts noise jitter at rest.
- **Why friction 0.8 inverts the ranking.** The latency-trained policies push gently and stop 4 to
  6 cm short, at rest. The others push hard; extra friction damps the oscillation that the
  delay causes. A policy that never saw latency passes a harder-looking test by luck. The seed
  range (0.00 to 1.00) shows how little that is worth.
- **Where wide + latency fails on pseudo-real.** In the four seeds inspected, the block rests on average 21 to 25 mm
  past the mark, just outside the 20 mm tolerance. No failure oscillates.
- **Force limit 9 N.** Outside every trained range, yet most regimes keep their success. Being
  outside the range means "no evidence", not "will fail".
- **Identification.** One noisy 8 s log gives friction 0.411 (true 0.45), mass 1.395 kg (true 1.3)
  and the delay exactly. That is enough for 1.00 on pseudo-real. The price is visible too: this
  regime scores 0.02 on "only latency", because its light, low-friction case is outside its range.
  Fitting without shifting the log by the delay gives friction near 0 and a mass near 3 kg.
- **Trials.** 78 trials give a Wilson half-width of 0.1 at a rate of 0.7. The README says about 80.
- **Incident WM6.1.** Its oscillation depends on the computer. "Only latency" reproduces an oscillation
  here (8 direction changes); "only friction" does not (0.4).

## Mutations a test catches

Constant generator seed inside the sampler; latency range without its top value; latency by
rounding a uniform; best episode instead of mean; standard deviation never refitted; unclipped
overlap; exclusive range ends; Wilson without its centre shift or with a wrong last term;
velocity instead of velocity change; log not shifted; stops included; friction without a sign.
