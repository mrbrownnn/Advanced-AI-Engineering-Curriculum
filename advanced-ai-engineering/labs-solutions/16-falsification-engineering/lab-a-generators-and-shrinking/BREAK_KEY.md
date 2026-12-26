# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no `bugged_*.py`; the
faults are in the provided service (the module's planted bug is in Lab D).

## Faults in `_shared/payments.py`

1. A new `effect_id` per attempt, so the dedupe table never matches a retry.
2. Cancellation is recorded but not rechecked before the retry
   (`INV-NO-EFFECT-AFTER-CANCEL`).
3. With `ack_before_commit=True` or a small `dedupe_capacity` (not the shipped
   defaults) there are more; Labs C and D use those switches.

## Reference checks

- F-16 original trace: 24 predicate calls, 8 accepted, rejections 12 no
  failure, 3 out of domain, 1 different signature. This matches Lesson 16.2.
- Minimized: `open(B)`, `transfer(i1, B, 1, (ack_lost, none))`, replays 20/20.
- State machine with seed 16: a 6-step original (two `read`, one `open`, three
  transfers) that shrinks to the same 2-step shape (intent `i3`), 14 calls.

## Observed reference run (synthetic; 1000 raw draws x 5 seeds)

| | filtered | constructive |
|---|---|---|
| rejection rate | 0.609 | 0.000 |
| boundary reach | 0.825 | 1.000 |
| `amount:100` hits per seed | 0.2 | 172.8 |
| failing valid draws per raw draw | 0.035 | 0.402 |
| mean shrink ratio (40 failures) | 0.403 | 0.407 |
| mean predicate calls, delete first | 18.8 | 17.4 |
| mean predicate calls, fault first | 26.7 | 33.5 |
| replay of minimized case | 20/20 | 20/20 |
| naive shrink leaves the domain | 100% | 100% |

## Did the hypothesis hold?

Partly, and part of it is by construction.

- Boundary reach: yes. But the reference constructive generator boosts amounts 1
  and 100 and never draws an invalid step, so zero rejection and higher reach
  follow from the design. It is not a finding about constructive generation in
  general.
- Minimization: **no improvement**. Shrink ratio and replay are the same for
  both sources. Signature-aware shrinking is what gives validity; the generator
  does not.
- Shrink order matters for cost: fault-first needs more predicate calls.
- The naive shrinker loses every case because deleting `open` always produces a
  harness error. That follows from this domain having a precondition.

## Flaky fault (ack lost with probability 0.6, 30 seeds)

| tries per candidate | starts reproduced | reach 2 steps | replay of result |
|---|---|---|---|
| 1 | 16/30 | 75% of started | 0.61 |
| 3 | 26/30 | 100% | 0.59 |
| 10 | 30/30 | 100% | 0.59 |

Retrying inside the predicate repairs shrinking, not the reproduction rate of
the minimized case.

## Expected answers

- Correlated choices (same fault on both attempts): `ack_lost, ack_lost` still
  duplicates, but any case that needs two different faults disappears, for
  example `(req_lost, ack_lost)` ending `UNKNOWN` with one effect.
- Non-claims: concurrency, receiver crash, third attempt, late redelivery,
  stale versions, amounts outside 1..100.
