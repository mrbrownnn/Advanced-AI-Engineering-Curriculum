# LAB D — Upgrade and Recovery Release Gate

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 14.5, 14.6,
Incident 14.1). The source trace follows
[§09](../../README.md#09-required-evidence--rubric).

**Needs Lab A.** This lab imports your `replay.py` and `engine.py` from
`lab-a-history-replay/starter/`. Finish Lab A first.

## The situation

Two workflow versions are running. Some runs are finished, some wait on an activity, a
timer, an approval or a compensation, and one is close to the history limit (a toy
limit of 100 events). A new release is proposed. Should it ship, and where should old
runs go? Separately: a team tests recovery by restarting processes at random. Would
crashing at chosen boundaries find more, for the same number of trials?

Everything is a simulation. Read `fixtures/corpus.py`. Keep `fixtures/pipeline.py`
closed until your report is written: it holds the seeded defects you are hunting.

## PREDICT gate

Commit `report.md` §1-2 before running anything in `experiments/`.

## What to build (`starter/`)

| File | You write | Tests |
|---|---|---|
| `revisions.py` | a release candidate that serves old and new runs | `test_gate.py` |
| `gate.py` | per-history replay and limit check, release decision, retirement rule | `test_gate.py` |
| `faults.py` | targeted and generic injection plans, oracle, rates, recovery queue | `test_faults.py` |

## BREAK

Ship `v3_naive`, then `fulfil_v2` for every run, then your patch: which histories does
each strand, and under which routing? Then run the two injection strategies against the
five seeded defects. Find a defect each strategy misses, and explain why from timing.

This lab has no planted-bug file (Lab A has the one for this module).

## Run

```bash
cd 14-durable-agent-runtime/labs/lab-d-release-gate
python -m pytest tests -q
python experiments/run_gate.py             # matrix, replay cost, recovery queue
python experiments/run_injection.py        # targeted vs generic
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Coverage of §06

Covered in simulation: replay of every active version and state, near-limit history,
routing, compatibility matrix, targeted versus generic injection with one preregistered
oracle and budget, crash coverage with denominators.

Partly covered: history size and replay latency are timed on this toy and depend on
your machine; queueing is computed, not load-tested; task and activity attempt counts,
cost and manual intervention are not instrumented.

You do on your own: the canary/rollback/routing plan (write it in the report) and the
pinned source trace (read the public repository at the commit given in `report.md`).
No durable runtime is installed or executed here.

## Submit

`report.md` including the plan and the source trace, your `starter/`, and the
`results/` run directories you cite.
