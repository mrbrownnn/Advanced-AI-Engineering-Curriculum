# LAB B — Effect Safety and Compensation

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 14.2, 14.3).

## The situation

A workflow debits an account, publishes messages and runs a four-step order. A reply
can be lost after the other side has committed. Retrying is the only way to make
progress, so retrying must be safe.

All of it is a simulation: `../_shared/sim.py` gives a small transactional store
(`TxStore`), a broker, crash injection and an exhaustive interleaver;
`fixtures/services.py` is a fake external service with scripted failures.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_effects.py`.

## What to build (`starter/`)

| File | You write | Tests |
|---|---|---|
| `receiver.py` | canonical intent hash, `purge`, an atomic receiver and a check-then-act receiver | `test_receiver.py` |
| `recovery.py` | what to do with an activity after a restart | `test_receiver.py` |
| `outbox.py` | domain change + outbox, relay, inbox consumer with dead letters | `test_outbox_saga.py` |
| `saga.py` | intent before effect, reconcile unknowns, compensate in reverse order | `test_outbox_saga.py` |

The tests crash your code at every boundary and run every interleaving of concurrent
deliveries. Keep one store access between `yield`s in the receivers.

## BREAK

Run your check-then-act receiver through `run_effects.py` and name the exact windows
where it debits twice. Then break your own atomic design: expire the key, reuse it
with another amount, take over with a newer epoch, fail a compensation, make a step's
outcome unknowable. Any duplicate debit inside the supported scope (same key, within
retention) falsifies your design.

This lab has no planted-bug file (Lab A has the one for this module).

## Run

```bash
cd 14-durable-agent-runtime/labs/lab-b-effect-safety
python -m pytest tests -q
python experiments/run_effects.py          # results/<stamp>-effects/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Coverage of §06

Covered in simulation: atomic key + intent hash + outcome, check-then-act contrast,
concurrent duplicates, crash after commit before acknowledgement, retention expiry,
key conflict, timeout, partial effect, stale epoch, relay duplicate, poison message,
dependency-ordered compensation and manual recovery.

Not covered by code: **stale read** (reading a lagging replica) is not modelled; discuss
it in the report. Real database isolation levels, unique constraints and a real broker
are not exercised. Reconciliation time is not measured.

## Submit

`report.md`, your `starter/`, and the `results/` run directories you cite. The
duplicate/loss matrix in the report has one row per case W1-W4, C1-C3 and R1.
