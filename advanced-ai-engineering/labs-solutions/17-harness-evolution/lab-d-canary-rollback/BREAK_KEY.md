# LAB D — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_rollback.py` flips the route and hands over sessions, then lists the
records at once. Requests that the new version had already started are still running.
They write `order_v4` records after the list was taken, so they are never converted.
The report is consistent with the snapshot and looks clean. Repinning stops new
requests, not running ones. Fix: after repinning, wait until no new-version request is
in flight, then list and convert.

Observed: seeds 1, 2, 3, 17 leave 2, 5, 3, 3 unreadable records while reporting 69, 65,
74, 67 conversions.

## Observed reference results (`run_canary.py`)

| design | detection | false alarm | ramp pass, no drop | false ramp |
|---|---:|---:|---:|---:|
| equal 240/240 | .146 | .024 | .174 | .027 |
| equal 2210/2210 | .802 | .025 | .862 | .026 |
| unequal 240/4560 | .171 | .011 | .335 | .048 |
| unequal 1327/25213 | .821 | .017 | .880 | .033 |

- Drop of 1 / 2 / 4 points at the 2210 horizon: detection .31 / .80 / .999.
- Ten looks: .868 detection, .097 false alarm. alpha/10: .580 and .012.
- 553 sessions per arm, ICC 0.3: .537 by session; false alarm .076 if rows are used.
- 1050 sessions per arm: .806 by session, false alarm .025; .079 by row.
- Mix shift, true effect 0: before/after -.020, concurrent -.001.
- Reference rollback (seed 17): 68 converted, 20 quarantined, 19 sessions repinned,
  0 unreadable.

## Reading the hypothesis

It held: about 0.80 at the target horizon, 0.15-0.17 at 20 minutes, and nominal false
alarms only with one look and session-level analysis. These follow from the Bernoulli
fixture; they check the planning arithmetic, not production traffic. The unadjusted
and row-level analyses break the false-alarm claim.

## Expected answers

- Stop rules only remove exposure. Only the ramp gate at its horizon authorizes growth.
- Persisted `order_v4` records and pinned sessions survive a router flip.
- Latest safe start: day 14 (60-day notice), day 44 (90-day notice).
