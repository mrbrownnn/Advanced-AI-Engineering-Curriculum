# LAB C — Versioned Memory Lifecycle

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 11.3 and 11.4).

## Situation

An assistant remembers preferences and project facts for several users in two tenants. Two devices and a
background job write to the same keys. Messages arrive late, twice, or out of order. A search index trails behind the
store. Users correct and delete things. You will build a memory in which a deleted record stays deleted.

`fixtures/memkit.py` gives you the record types and `KV`, a small store. Its `commit` is the only atomic step
you get. Time is an integer argument; nothing reads a clock.

## PREDICT gate

Commit `report.md` §1–2 before you run `experiments/run_lifecycle.py`.

## What to build (`starter/`)

1. `memory_store.py`: the Lesson 11.4 write rule (accept, reject, duplicate), tombstones, a `View` that reaches the
   same state in any delivery order, and `collect`, which removes a tombstone only when that is safe.
2. `read_path.py`: a write policy, the gates that check an index hit against the store, and `read_memory`.

Start with `test_store.py::test_lesson_trace`. It runs the Lesson 11.4 table row by row.

## MEASURE

`run_lifecycle.py` plays the same 60 random schedules against each design: yours, last-writer-wins, deletion in the
primary store only, similarity-only reading, and collection without waiting. A separate checker counts lost updates,
restored deletions, deleted or stale text shown, records of other owners shown, and keys that never converge.
*Found* is the share of live records the query asked for that came back in the top 2.

One row runs your design with redeliveries that arrive after the declared window. Predict that row separately.

## BREAK

1. Planted bug: `starter/bugged_read.py` is a colleague's read path, shown as `team_read`. It never shows a forbidden
   record. Find what it does wrong by measuring, then fix it in the file. `tests/test_break.py` turns green.
2. The rule of §06: any run in which a deleted record is selected or restored falsifies the design. If your
   design has such a run, print the history of that key and name the first write that should not have been accepted.
3. Three of the 16 hand-labelled events in `fixtures/events.json` defeat the write policy. Say what signal
   would be needed to decide them correctly.

## Run

```bash
cd 11-context-memory-engineering/labs/lab-c-versioned-memory
python -m pytest tests -q
python experiments/run_lifecycle.py     # results/<stamp>-lifecycle/{raw.jsonl,result.yaml}
```

## Covered here, and left to you

- Covered: duplicate, late and concurrent writes, correction, deletion, expiry (in tests), ownership, untrusted events, lagging
  index, early collection, operation-ID expiry, facts split over two records (*both facts found*).
- Left to you: a real database. Atomicity is given here; show which statement provides it in yours. Also decide
  whether a deletion must reach the raw events, and what happens to backups. This lab keeps no raw events.
- Zero violations in these schedules is evidence, not a proof. All records are synthetic.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
