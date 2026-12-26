# LAB C — Parallelism, Fencing, and Durable HITL

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 14.3, 14.4).

## The situation

Five children run in parallel and some are slow, repeated or retried. A worker pauses,
loses its lease and then wakes up. A human approves an action hours later, maybe
twice, maybe for the wrong version. The process restarts in the middle of all of it.

Everything is a simulation: simulated clock, in-memory journal and store
(`../_shared/sim.py`), fake identity, lease and executor (`fixtures/parties.py`).
The signatures are HMACs with toy secrets; they stand in for real authentication.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_coordination.py`.

## What to build (`starter/`)

| File | You write | Tests |
|---|---|---|
| `join.py` | persisted membership, five join rules, deadline, cancel, late and duplicate handling, work accounting | `test_join.py` |
| `fencing.py` | epoch check at the resource, barrier at takeover | `test_fencing.py` |
| `approval.py` | authenticated, version-bound, expiring approval with an audit trail | `test_approval_capacity.py` |
| `capacity.py` | the history estimate of Lesson 14.4 | `test_approval_capacity.py` |

Tests restart your code after every boundary and redeliver the unacknowledged input.

## BREAK

Inject duplicate and late children, deadline and cancel, a resumed stale writer
(fenced and unfenced, with and without barrier), and wrong, late, expired, forged and
unauthorized approvals. Accepting any stale or misbound action falsifies safety. Find
the one placement of the stale write that a fenced resource still accepts after the
lease has moved, and explain it.

This lab has no planted-bug file (Lab A has the one for this module).

## Run

```bash
cd 14-durable-agent-runtime/labs/lab-c-fanout-fencing-approval
python -m pytest tests -q
python experiments/run_coordination.py     # results/<stamp>-coordination/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Coverage of §06

Covered in simulation: all-of, quorum, any-of, partial success, timeout, cancellation;
takeover with and without barrier; approval variants; join state machine, fencing
trace, approval audit; history growth.

Partly covered: the growth rows from your journal are **toy measurements** of this
lab's journal, not of any workflow runtime. Payload sizes are chosen. Retention is not
modelled by the code: declare it and compute retained storage yourself. Join latency
on real hardware is not measured.

## Submit

`report.md`, your `starter/`, and the `results/` run directories you cite.
