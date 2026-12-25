# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_ledger.py`, `admit`: it adds the reservation for every resource and, on
rejection, gives back only the amounts of the resources that failed. The amounts for the
resources that did fit stay in R with no ticket, so nothing can ever release them.

Why it is wrong: a refused action must change nothing. Why it hides: R only grows, so
`C + R <= B` always holds, and C stays correct. In Example B, rows 2c and 3a leak 0.03 USD
and 1 model call. Everything looks right until row 6, which is refused although it fits:
0.1545 + 0.03 + 0.078 = 0.2625 > 0.25.

How to see it: log R whenever nothing is in flight. It should be 0. With the limits of
Example B, alternate a 0.30 USD call (refused) with a 0.03 USD call:

| round | small call admitted | C model calls | R model calls (nothing in flight) |
|---:|---|---:|---:|
| 1 | yes | 1 | 1 |
| 2 | yes | 2 | 2 |
| 3 | yes | 3 | 3 |
| 4 | **no** (`model_calls`) | 3 | 3 |

Half of the call budget is lost and the episode ends early with a believable budget
reason. Fix: compute `failing` first, and add to R only if it is empty.

## Reference results (100 seeds x 9 kinds, step cap 30)

492 episodes are solved by the baseline; 400 are genuinely stalled.

| Policy | Calls saved on stalled | False stops (95% CI) | Verified | uUSD per success |
|---|---:|---:|---:|---:|
| step_cap | 0% | 0.0% (0.0-0.7) | 492 | 157392 |
| repeat_3 | 42.5% | 47.4% (42.9-51.9) | 259 | 193328 |
| repeat_6 | 37.5% | 21.5% (18.0-25.4) | 386 | 143813 |
| delta_w2 | 80.0% | 22.8% (19.1-26.7) | 380 | 76592 |
| delta_w4 | 71.7% | 12.8% (10.0-16.1) | 429 | 83231 |
| delta_w8 | 55.0% | 2.6% (1.4-4.5) | 479 | 97127 |
| delta_w12 | 38.6% | 1.2% (0.4-2.6) | 486 | 115975 |

Replay agreement is 100%. With `--cap 60`, `delta_w8` saves 77.5% at 2.6% false stops: the
saving grows with the cap, the false stops do not.

## Did the hypothesis hold?

At a 5% tolerance: yes for windows 8 and 12, no for windows 2 and 4. The short windows
save more and look better per success, but part of that saving comes from stopping episodes
that would have been solved. That is the falsifier named in §06. At a 1% tolerance no
window passes.

Expected explanations:

- `queued_poll` and `self_recovering` cause almost all false stops. For a while they are
  identical to a real stall. No detector that looks only at the past can separate them.
- `repeat_3` stops `steady_poll`, where every call makes progress, and it saves nothing on
  `alternating` or `endless_novel`. This is the `poll(job-7)` example of Lesson 12.4.
- What follows from assumptions: that saving is positive is close to certain, because the
  stalled kinds never recover. The false-stop rate depends on the geometric lengths of flat
  stretches in `fixtures/tasks.py`.

## Example B with a limit of 0.20 USD

Rows 1 to 3b do not change. Row 6 is refused: 0.1545 + 0.078 = 0.2325 > 0.20.
