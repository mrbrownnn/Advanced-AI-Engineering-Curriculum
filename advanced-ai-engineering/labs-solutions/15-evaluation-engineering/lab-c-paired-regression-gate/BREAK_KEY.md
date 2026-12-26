# LAB C key (instructor)

## Planted bug: `bugged_slice_report.py`

It builds a users x slices table and fills cells for users who never ran a slice with
0. Those users then count as observations of "no difference". The mean shrinks toward
0, the sample size is overstated, and the interval narrows. A harmed slice can pass.

It is invisible on R-15 and P-15, where every user has every task. It shows when slice
membership is unbalanced: the reported `blocks` equals the number of all users, adding
users who never ran T4 moves the T4 interval, and in the test simulation (20 users with
T4 among 100, true effect at the margin -0.2) the buggy report passes in every
replication (nominal about 0.025).

Fix: for each slice, use only the users with at least one row in it, and size the t
interval by that count; with fewer than two, the state is undetermined.

## Observed reference results (synthetic)

- R-15: primary [-0.087, 0.587], T4 [-0.506, 0.306], INCONCLUSIVE.
- P-15: primary [0.270, 0.522], T4 [-0.911, -0.256], HOLD. Row interval [0.182, 0.610]
  is wider than the block interval (negative correlation inside a user).
- 40 synthetic releases, no harm on T4: all means positive; 3 RELEASE, 37 INCONCLUSIVE.
  Harm 0.3 on T4: 0 RELEASE, 14 HOLD, 26 INCONCLUSIVE.
- Block / row t interval width, 40 seeds, 20 blocks of 4:

  | rho | mean ratio | seeds with block narrower |
  |---:|---:|---:|
  | 0.0 | 1.07 | 12/40 |
  | 0.2 | 1.34 | 1/40 |
  | 0.5 | 1.67 | 0/40 |
  | 0.8 | 1.96 | 0/40 |

- Coverage, 1000 replications (row bootstrap / block bootstrap / block t):
  G=10: 0.740 / 0.892 / 0.946. G=40: 0.784 / 0.937 / 0.953.
- Planning: 44 blocks; simulated pass rate 0.223 (G=10), 0.788 (44), 0.801 (46);
  false pass at the threshold 0.024 and 0.025.
- Rerun until pass, k=5: 0.119 observed, 0.119 by formula. Choosing the best of 5 null
  metrics: 0.119 unadjusted, 0.027 with alpha/5.
- A truly harmful slice (mean -0.15, margin 0.05): with 3 users it "passes" in 27% of
  samples (often all zeros, so zero width); refuted in 2% at 10 users, 19% at 40, 59%
  at 160. Tiny slices mostly cannot decide, and very tiny ones can decide wrongly.
- Deleting P-15's losing rows turns HOLD into RELEASE.

The hypothesis **held**: block and row analysis differ on clustered data, and
positive-mean cases that are INCONCLUSIVE and HOLD exist. At rho=0 the two intervals
agree on average, which is the expected null. The size of the gap for rho>0 follows from
the generator's correlation, so it is a demonstration, not a discovery.

## Expected answers

- No Bonferroni for all-must-pass: a false release needs the violated gate to pass.
- The block bootstrap still undercovers at 10 blocks; the block t is near nominal here
  because the simulated block effects are Gaussian.
- A t interval on a 3-user slice with identical values has zero width. A predeclared
  minimum block count would be a sensible addition to the contract.
