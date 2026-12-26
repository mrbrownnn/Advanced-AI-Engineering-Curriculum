# LAB A — Incremental Index Visibility and Delete Convergence

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 10.1 and 10.2).

## Situation

Your search service ingests document changes from a queue. The queue delivers events late, twice and out
of order. Several workers write at once. Each change goes to several representations and replicas, and a
result cache sits in front. Users report deleted documents and old answers, while every worker reports success.
You will build the write rule and the read rule that make this safe, then measure where staleness comes from.

## PREDICT gate

Fill in and commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

Read `fixtures/substrate.py` first (about 5 minutes). It provides the event type, a store with a conditional
write, representations and replicas. Time is an argument, never the real clock.

1. `ledger.py`
   - `decide`: the acceptance table of Lesson 10.2.
   - `apply_event`: the same rule when another worker can write between your read and your write.
   - `collect_tombstones`: remove a tombstone only when every representation has it and it is old enough.
2. `visibility.py`
   - `progress_watermark`, `visibility_split`, `stale_fraction`: the arithmetic of the freshness ledger.
   - `pinned_read`: one request, one snapshot, across all representations. Its docstring lists six rules.
     Do this one last. It is the mixed-version table of Lesson 10.2 as code.

`fixtures/readme_traces.json` holds the README's solved traces and mastery events 1-9.

## BREAK

- `starter/bugged_cache.py` runs in the read path and has one real defect. `tests/test_break.py` stays red
  until it is fixed. Do not start by reading the code. Run `experiments/run_freshness.py`, compare the
  cached path with a direct probe of the replica behind it, and form a hypothesis. Then fix it in place and rerun.
- In `run_convergence.py`, find the shortest retention in the sweep with no resurrected document. Explain it
  from the delivery delays.

## Run

```bash
cd 10-advanced-rag/labs/lab-a-index-visibility
python -m pytest tests -q
python experiments/run_convergence.py   # needs ledger.py
python experiments/run_freshness.py     # needs visibility.py; uses bugged_cache.py as it is now
```

Results go to `results/<stamp>-<name>/`. Earlier runs are never overwritten.

## Covered here, and left to you

- **Covered:** event order, duplicates, delay, branch failure, races, retention, replica and cache lag;
  visibility distributions, stale and partial reads, monotonic versions, idempotence.
- **On paper in `report.md`:** rollback and recovery time.
- **Needs a real store:** refresh settings, real thread races, clock skew, and access checks on live reads.
  Here races are forced in a fixed order, and all delays are synthetic.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
