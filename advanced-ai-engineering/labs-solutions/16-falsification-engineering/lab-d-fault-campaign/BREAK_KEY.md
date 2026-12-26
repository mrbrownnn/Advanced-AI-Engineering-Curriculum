# LAB D — Instructor / BREAK Key

Open only after submitting.

## Planted bug

`starter/bugged_replay.py`, `replay_seed`: the case seed is shifted by 5 bits and
only the low 5 bits of the replay index are kept. One case therefore has at most
32 distinct seeds, and replay 33 onward repeats replay 1 onward.

At seed 163 the bugged harness gives 9/20 (20 distinct seeds), 64/200
[0.256, 0.389] and 129/400 [0.277, 0.371], both with only 32 distinct seeds.

Fix: keep the whole index, for example `(case_seed << 32) | index`.

How to find it: count distinct seeds or latencies, or repeat with many case
seeds and compare the spread of the rate with the binomial spread.

| at n=400, 60 case seeds | bugged | fixed |
|---|---|---|
| sd of the rate | 0.092 | 0.027 (binomial 0.023) |
| 95% interval covers 0.328 | 17/60 | at least 51/60 |

## Observed reference run (synthetic)

- Race, seed 163: 7/20, interval [0.154, 0.592] (equal to the count in
  Lesson 16.5, by chance); 72/200, [0.294, 0.431]. The README reports 60/200;
  its random stream is not reproducible here.

| budget (30 seeds) | coverage yield | risk yield | risk - coverage, 95% bootstrap |
|---|---|---|---|
| 60 | 0.497 | 0.451 | -0.047 [-0.123, 0.027] |
| 200 | 0.198 | 0.177 | -0.022 [-0.035, -0.008] |
| 800 | 0.056 | 0.051 | -0.005 [-0.007, -0.003] |

- Both policies together reach 8 clusters; at budgets 200 and 800 neither policy
  has a cluster the other never found across 30 seeds.
- Confirmation: every discovered case replays 20/20 (faults are scripted).
- Workload sample: 135/3000 fail, 0.045 [0.038, 0.053]. Search cases fail 0.79
  of the time. A clean run of 3000 would have supported only p <= 0.001, and only
  for this traffic mix.

## Did the hypothesis hold?

**No.** The risk-weighted policy did not beat the coverage baseline; at 200 and
800 it was worse, and at 60 the interval includes zero. Likely reasons, each to
be tested as a new campaign, not by editing this one: risk weights draw the
expensive faults and repeat the same clusters; coverage picks the best of 20
candidates, so it gets a selection step the risk policy does not have; several
severe clusters are reachable with common faults.

## Expected answers

- Adaptive trials are neither independent nor drawn from traffic, so neither
  bound applies.
- With broken cleanup the first multi-effect case raises `ContainmentError`.
  Without the postcondition, later cases inherit effects from earlier ones.
