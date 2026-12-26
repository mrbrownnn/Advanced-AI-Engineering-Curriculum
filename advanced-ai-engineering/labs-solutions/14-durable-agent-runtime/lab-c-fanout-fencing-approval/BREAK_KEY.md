# LAB C — Instructor Key

Open only after submitting the lab report. No planted-bug file in this lab.

## Observed reference results (`run_coordination.py`)

| policy | status | decided at (s) | counted | work, cancel | work, no cancel |
|---|---|---|---|---|---|
| any | satisfied | 2 | 1 | 10 | 29 |
| quorum 3 | satisfied | 4 | 3 | 17 | 29 |
| quorum 4 | satisfied | 8 | 4 | 25 | 29 |
| all | not_satisfied | 10 | 4 | 27 | 29 |
| partial 3 | satisfied | 10 | 4 | 27 | 29 |

No join changed under a restart at any of its 14 boundaries.

Fenced stale write (`c`, epoch 7):

| placement | with barrier | without barrier |
|---|---|---|
| before takeover | accepted | accepted |
| after takeover, before new owner's first write | STALE_EPOCH | **accepted** |
| after new owner's first write | STALE_EPOCH | STALE_EPOCH |

An unfenced resource accepts all of them.

Approval: unauthorized (eve), wrong_version (p2), accepted and executed once (t=40),
duplicate (t=41), expired (t=120).

Toy growth: about 1 event per child attempt here (one `Child` event, no scheduled or
started events), against the lesson's assumed 6. At 500 children: 501 toy events,
3.1 MB embedded vs 151 kB by reference, excluding the objects themselves.

## Verdict on the hypothesis

- "Epochs reject resumed stale writers": **not true as stated**. Without a barrier (or
  lease validation at the resource) a fenced resource accepts the stale write that
  arrives before the new owner's first write. It holds after the resource has seen the
  new epoch.
- "Durable membership and approval binding preserve declared outcomes after restart":
  supported in this simulation at every crash point tested.
- The "before takeover" acceptance is correct: the writer was still the latest owner
  the system knew, although its lease had expired. Epochs do not enforce expiry.

## Expected report points

- The barrier itself is not atomic across resources: a crash mid-takeover leaves some
  resources on the old epoch until takeover is retried. The new owner must not start
  work before `take_over` returns.
- Fencing does not undo write `a`.
- Quorum work 4-of-5: 2+3+4+8 (c4 cancelled at 8) + 5 + 3 = 25 child-seconds.
