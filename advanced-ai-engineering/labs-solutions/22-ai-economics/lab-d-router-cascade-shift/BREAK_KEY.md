# LAB D — instructor key

No planted bug in this lab (the module's planted bug is in LAB C). Numbers are from
`experiments/run_shift.py` with the reference: synthetic paired tasks, seed 22,
n=4000, weak-model-hard share 0.4 -> 0.8, router share matched to the cascade's base
escalation share (0.332).

## Observed reference results

| slice | policy | strong share | success (LCB) | P95 s | CPS USD | wrong accepted |
|---|---|---|---|---|---|---|
| base | always strong | 1.000 | 0.886 (0.876) | 2.52 | 0.006768 | 0 |
| base | router, fixed share | 0.332 | 0.770 (0.757) | 2.05 | 0.003130 | 0 |
| base | cascade | 0.332 | 0.868 (0.857) | 2.91 | 0.003216 | 345 |
| shift | always strong | 1.000 | 0.822 (0.810) | 2.52 | 0.007297 | 0 |
| shift | router, fixed share | 0.332 | 0.584 (0.568) | 2.02 | 0.004131 | 0 |
| shift | router, frozen threshold | 0.586 | 0.692 (0.677) | 2.28 | 0.005469 | 0 |
| shift | cascade | 0.446 | 0.760 (0.747) | 3.04 | 0.004573 | 628 |

Cascade minus fixed-share router success: +0.097 [+0.085, +0.110] on base, +0.177
[+0.162, +0.192] on shift.

Gates (LCB >= 0.80, P95 <= 3.0 s): base feasible = cascade, then always strong;
the cheaper routers fail quality. After the shift only always strong is feasible.
Rollback trigger: cascade success LCB below the floor or P95 above the ceiling,
roll back to always strong.

Load: cascade P95 2.91 / 4.15 / 7.27 s at load 0 / 0.3 / 0.6.

## Hypothesis

It held on the main configuration: escalation 0.332 -> 0.446, wrong accepted 345 ->
628, CPS rise +0.00136 USD (+42%) against the router's +0.00100 USD (+32%).

It is not general. Of 64 search cells, the cascade's CPS rose no more than the
router's in **1 cell by USD** and **13 cells by percent**. The USD cell is f_hard 0,
strong price 0.0015, router share 0.1 (0.000412 against 0.000423). The percent
cells have a cheap strong model or a low router share. State the measure before
running; the two disagree.

A fixed-share router's cost per task cannot change under shift, so its CPS rise
comes only from lost success. The cascade's rise comes from cost and lost success.
That part follows from the definitions.

## Expected answers

- Cascade cost includes weak and verifier on every task.
- "Cheaper CPS" does not mean legal: the fixed-share router is cheapest and fails
  quality on both slices.
- Holding the share and holding the threshold are different policies under shift.

## Limits

Verifier rates per class are assumed (`f_hard` 0.30, `f_easy` 0.15). Router scores
are invented. Load is a latency stretch factor, not a queue. The pinned RouteLLM
trace is the learner's work.
