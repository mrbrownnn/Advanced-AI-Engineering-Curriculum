# LAB A — History, Replay, and Crash Recovery

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 14.1).

## The situation

A workflow reserves four items, asks for a quote, waits 30 seconds and sends a
notification. The process running it can die at any instant, and the task queue will
deliver the work again. The only thing that survives is the history. You build the
runtime that turns a history back into the same decisions.

Everything is a simulation in one process (`../_shared/sim.py`): an in-memory
append-only history, a clock that moves only when told to, a queue that redelivers,
a fake activity service, and crash injection before and after every append, delivery,
dispatch, commit and acknowledgement. Read that file first; it is short.

The activity service here already keeps one effect per key. Building that receiver is
Lab B. Your part here is to send it the same key every time.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_detection.py`. Predict, for
each revision in `fixtures/workflows.py`, which of the four detectors will notice it.

## What to build (`starter/`)

- `replay.py`: `reduce`, `fold`, `replay` (pure; no I/O).
- `engine.py`: `start`, `signal`, `run_task` (every durable write).

Suggested order: `test_replay.py`, then `test_engine.py`. The sweeps crash at every
boundary and at every pair of boundaries, so there is no lucky crash point.

## BREAK

1. The revisions in `fixtures/workflows.py` each smuggle in a nondeterministic input or
   change the command order. Your replay must expose the harmful ones and accept
   `refactor_only`.
2. Planted bug: `starter/bugged_checkpoint.py` saves checkpoints for long histories.
   Recovered state looks reasonable. Find out when it differs from a full replay,
   explain why, and fix it in place. `tests/test_break.py` is red until you do. It
   does not depend on your other code.

## Run

```bash
cd 14-durable-agent-runtime/labs/lab-a-history-replay
python -m pytest tests -q                  # your starter/
python experiments/run_detection.py        # results/<stamp>-detection/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Coverage of §06

Covered: recorded commands and separate activities; clock, random, config, unordered
iteration, direct I/O and command-changing revisions; crashes around transition
acknowledgement, task delivery, activity schedule/result, checkpoint and history
writes; reconstruction tests, replay corpus, nondeterminism report, recovery times.

Not covered: a real durable runtime, a real database or real process kills. Recovery
times are simulated; they show the effect of the queue's visibility timeout, not how
fast any product recovers.

## Submit

`report.md` (sections 1-2 committed before any experiment), your `starter/`, and the
`results/` run directories you cite.
