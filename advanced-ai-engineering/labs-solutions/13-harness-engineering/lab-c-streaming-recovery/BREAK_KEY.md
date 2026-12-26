# LAB C — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_gateway.py` measures elapsed time by adding up attempt durations
(`spent += clock.now - start`). Backoff sleeps never enter `spent`. So the remaining time,
the per-attempt timeout and the give-up check all believe more time is left than there is.
The absolute deadline must be read from the clock (Lesson 13.5).

It is invisible when nothing fails, or when backoffs are short. Reference measurements
(deadline, finish time of the bugged gateway; the fixed one never passes the deadline):

| Script, retry-after | Deadline ms | Bugged end ms |
|---|---|---|
| hang (3 attempts), 1000 | 10,000 | 10,200 |
| rate_limit, rate_limit, hang, 3000 | 10,000 | 11,100 |
| rate_limit, hang, 2500 | 6,000 | 8,700 |
| connect_error, hang, 0 | 6,000 | 6,400 |

Shortest route: log `start_ms`, `timeout_ms` per attempt and check
`start_ms + timeout_ms <= deadline`. Fix: `spent = clock.now - began`, or use one
`deadline_at` as `run_with_recovery` does.

## Reference results (scripted faults, simulated clock, seed 13)

- Stream of 580 bytes: 579 single cuts, 167,331 double cuts, one byte per chunk, 5,000
  random partitions: 0 disagreements. The 2,048 partitions of a 12-byte event tail: 0.
  This is "no counterexample", not a proof over 2^579 partitions.
- 28 scenarios: 14 end without an accepted output. A = 2.07 attempts per root,
  A_tok = 2.77 (zero-accepted roots stay in the numerator). These depend entirely on the
  scenario list; they are not a failure rate.
- Nested limits 2, 3, 2: 12 dispatches free, 4 with a shared ledger of 4.

**Hypothesis: held** on the tested partitions and faults. It tests the implementation and
the declared protocol, so it can only be falsified by a bug or a missing rule.

## Expected answers

- `duplicate` is accepted: an identical redelivery is dropped by id. `reorder` and a lost
  event fail even when the buffers would parse.
- A hang retried once is accepted at 6,000 ms; twice the tokens are billed.
- A client timeout or cancel does not stop provider billing.
