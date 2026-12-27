# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

In `starter/bugged_agent.py` the planning loop passes `done` to the imagined update. That
name still holds the end flag of the **real** step just taken. The model never stored the end
flag of the sampled pair. Two things go wrong:

- On most real steps `done` is False, so an imagined exit is not terminal. `Grid.step`
  returns the start state when an episode ends, so the value of the exit becomes reward + gamma x value(start).
- On a real step that ends an episode, all imagined updates lose their future term.

The largest possible return is 1.0. Two-exit world (0.3 after 4 moves, 1.0 after 14 moves),
12,000 random real steps, alpha 0.2, seed 5:

| n_planning | Largest learned value | Value of small exit / large exit | Real greedy return (best 0.513) |
|---|---|---|---|
| 0 | 0.99 | 0.30 / 0.99 | 0.513 |
| 1 | 1.62 | 0.95 / 1.62 | 0.000 |
| 5 | 1.97 | 1.27 / 1.97 | 0.257 (takes the small exit) |
| 10 | 2.05 | 1.32 / 2.05 | 0.513 at this seed and moment |

The last row matters: the return can look right while the values are impossible. On the
maze of the experiments (n = 20, epsilon 0.3, 3,000 steps, seed 0) the largest value is 1.46 and the greedy
return is 0.0 against 0.698.

Shortest route: compare the largest value with the largest possible return, then set
`n_planning` to 0. The error disappears, so it is in the imagined updates. Fix: store the end
flag with the outcome and use the stored flag.

## Reference results: fixed map

20 seeds, epsilon 0.3, target 0.9 x optimal return held for 4 evaluations, better of two step sizes per method.
Median real steps, and Q-learning / Dyna-Q with a 95% bootstrap interval over seeds:

| Slip | n = 0 | n = 5 | n = 20 | n = 50 |
|---|---|---|---|---|
| 0 | 950 | 212.5; 4.5 [3.1, 6.3] | 287.5; 3.3 [2.3, 4.9] | 175; 5.4 [3.0, 7.3] |
| 0.1 | 937.5 | 287.5; 3.3 [2.3, 4.2] | 325; 2.9 [1.7, 4.9] | 375; 2.5 [1.7, 4.2] |
| 0.3 | 1200 | 587.5; 2.0 [1.6, 2.7] | 487.5; 2.5 [1.8, 3.2] | 512.5; 2.3 [1.8, 3.2] |

- **"Dyna-Q with n >= 5 needs fewer real steps": held** in every slip condition, when each
  method has its better step size.
- **"The advantage shrinks with slip": held for n = 5** (the intervals at slip 0 and 0.3 do
  not overlap). For n = 20 and 50 the point estimates fall but the intervals overlap.
- More planning is not reliably better. n = 50 makes 51 updates per real step and
  n = 5 makes 6, but its median is not clearly lower.
- At slip 0.3 and alpha 0.5, Dyna-Q misses the held target in 10, 12 and 14 of 20 seeds
  (n = 5, 20, 50) within 2,500 steps, and Q-learning in none. Each sampled outcome moves the
  value half way, so the values keep jumping, and planning does this many more times.
- Without slip the two step sizes give identical steps here. Until the first arrival both
  agents wander at random, and afterwards the order of the values is the same.
- The matched quantity is real steps. Updates and CPU time are not matched: about 0.004 s of CPU per 1,000
  real steps for n = 0 and about 0.05 s for n = 50, on the author's machine under load.

## Reference results: wall move

10 seeds, no slip, change before real step 2,000, 5,000 real steps afterwards. "Belief" is the
model probability that the old opening still works, averaged over seeds, at the end.

| alpha | n | Window | Median recovery | Not recovered | Belief |
|---|---|---|---|---|---|
| 0.1 | 0 | no model | censored | 10/10 | |
| 0.1 | 5 / 20 / 50 | all | censored | 7 / 10 / 9 | 0.16 / 0.07 / 0.07 |
| 0.1 | 5 / 20 / 50 | 1 | 4450 / 975 / 1125 | 4 / 2 / 1 | 0.00 / 0.00 / 0.10 |
| 0.5 | 0 | no model | censored | 7/10 | |
| 0.5 | 5 / 20 / 50 | all | 3037.5 / censored / censored | 4 / 9 / 5 | 0.27 / 0.12 / 0.14 |
| 0.5 | 5 / 20 / 50 | 1 | 1625 / 2212.5 / 1700 | 0 / 2 / 1 | 0.00 / 0.00 / 0.00 |

- **"The advantage shrinks when the map changes": not supported as stated.** Q-learning
  recovers worst of all. A Dyna-Q that keeps every outcome also recovers badly, and one that
  keeps only the latest outcome recovers in most seeds. The result depends on how the
  model forgets, not on having a model.
- A belief of 7% is enough to hurt: the old path keeps receiving imagined successes.
- The second cause is exploration. Both agents must bump into the new opening by chance. With
  epsilon 0.1 most runs of the author's trial never recovered, for every agent. This is why the experiment uses 0.3.
- With 10 seeds, differences between the window-1 rows are not resolved.
- `window=1` has its own price: with slip, a single outcome is a poor estimate of the
  probabilities. The experiment does not measure this.
