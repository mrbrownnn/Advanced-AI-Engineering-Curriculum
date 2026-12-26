# LAB B — instructor key

No planted bug in this lab. Numbers are from `experiments/run_frontier.py` with the
reference (synthetic prices, simulated fleet).

## Observed reference results

- Simulated `mu` at P95 <= 8 s: 2.110 tasks/s per replica; slot-limited peak 2.500.
- First win: PAR 1.5 at 6,128,282 tasks/month; PAR 3 at 10,764,183; PAR 4 at
  26,217,189.
- PAR 3 winning runs: 10,764,183-10,886,400; 11,536,834-12,096,000; from 12,309,484.
- Fine PAR sweep 1.2-5.0 in steps of 0.05: the first win never moves down, but 42
  of 76 steps do not change it (including steps where neither side wins). From PAR
  4.55 there is no win below 100M tasks/month.
- Peak check at 8M tasks/month: at PAR 3 the plan is 7 replicas; 5 (no headroom)
  still shows P95 6.36 s; 4 shows 7.42 s. At PAR 4, plan 9; 6 shows 6.39 s; 5
  shows 12.99 s.
- Flip points at 8M (success 0.915, rival 0.002582): F = 6,125; PAR = 2.268.

## Hypothesis

It held for 1.5, 3, 4. It is partly arithmetic: replicas never decrease as PAR
rises, so cost never decreases and the first win cannot move down. A **strict**
rise at every step is false: the threshold `(F + R c_rep)/price` depends on R, not
PAR, so nearby PAR values can share a first win.

## Expected answers

1. Each extra replica raises the break-even volume at once while adding capacity
   for about 1.21M tasks (PAR 3). The win is lost just above 10,886,400.
2. Self-hosting can never win once replica cost per task exceeds the API price:
   `c_rep * PAR / (mu h month) >= api price`, PAR about 4.70 here.
3. Fixed cost agrees with Lesson 22.6 (6,124), and so does PAR: with the 2,592,000 s
   month of Lesson 22.2 the flip is 2.27. A 730-hour month would give 2.30: declare
   the month before you compare results.
4. The losing ranges of Lesson 22.2 reproduce with the same 30-day month.

## Limits

Pooled replicas in the simulator queue less than one replica alone, so headroom
derived from a one-replica `mu` is conservative for large fleets. No failures,
lead time or autoscaling are modelled.
