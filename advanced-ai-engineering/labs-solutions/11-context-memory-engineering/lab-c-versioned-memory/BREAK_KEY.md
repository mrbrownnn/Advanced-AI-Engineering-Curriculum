# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. All records and schedules are synthetic.

## Planted bug

`starter/bugged_read.py` asks the index for `limit=k` hits and applies the gates afterwards. Hits of other users, deleted records and
old versions use up the k places, and the good records behind them are never looked at. Nothing forbidden is returned, so every
safety count is 0. The share of answerable facts found shows it: **0.584** with the bug, 1.000 after the fix (both facts found: 0.266, then 1.000).
Fix: rank all hits, gate them, cut to k last. In a large index, push the owner filter into the index query for the same reason.

## Reference results (`run_lifecycle.py`, 60 schedules of 400 steps)

| Design | Lost updates | Restored deletions | Deleted text shown | Other owner shown | Stale shown | Unconverged keys | Found |
|---|---:|---:|---:|---:|---:|---:|---:|
| versioned (reference) | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 |
| last writer wins | 5,886 | 562 | 523 | 0 | 0 | 0 | 1.000 |
| delete in primary store only | 0 | 0 | 4,731 | 0 | 1,334 | 380 | 1.000 |
| similarity only | 0 | 0 | 1,139 | 11,920 | 1,476 | 0 | 0.584 |
| collect at once | 0 | 133 | 309 | 0 | 0 | 0 | 1.000 |
| versioned, redelivery up to 3x the window | 0 | 25 | 57 | 0 | 0 | 0 | 1.000 |

**Hypothesis held:** each of the three named baselines fails at least one count. The schedules contain the faults these baselines cannot handle, so some
failure was expected; which counts stay at zero is the informative part. "Primary only" also reads without checking the store.

The last row is a limit of the design. It is safe only while the redelivery window is true.
After collection, a first write of the key (base None) that arrives late is accepted.

## A version number must not be used twice

The first reference followed Lesson 11.4 literally: version + 1, and a new key starts at 1. The experiment falsified it:
**2 restored deletions** in 60 schedules, all inside the window, after correct collection. History of one key (seed 7):

```
t=17   delete, base 1            ACCEPT, tombstone v2
t=97   tombstone collected       (window passed, view up to date)
t=99   set, base None            ACCEPT, v1        <- numbering starts again
t=108  a slow actor issues a set with base 2, the tombstone it read before t=97
t=112  that set arrives          REJECT, stored v1
t=118  delete, base 1            ACCEPT, tombstone v2
t=170  the set is redelivered    ACCEPT, v3: base 2 matches the NEW version 2, and the deleted key is back
```

This is the ABA problem: equal numbers, different history. The fix is in the design, not in the schedules. The store keeps one integer,
`version_floor`, the highest version ever removed, and a new key continues above it.
`test_version_numbers_are_not_reused_after_collection` fails without it. A learner who finds this by experiment deserves full credit.

Lesson 11.4 step 10 states both routes back after early collection: a late write with base none, and a reused version number.

## Injected faults and what stops them

- Retry: operation ID. Redelivery after the ID expired: base version. Delayed job after a delete: base version.
- Two writers between check and write: `commit` returns False; looking again separates a competitor from one's own retry.
- Late feed message after a tombstone: the view remembers the tombstone's version.
- Other tenant, expired, wrong task, summary of a changed or deleted record: the gates.

## Write policy

7 stored, precision 0.714, recall 0.833. e12 is an instruction dressed as a fact in a document: it needs source authority per topic. e13 is a passing
tool error: it needs a durability signal for tool facts. e14 is a lasting preference labelled one-off: it needs better classification of "from now on".
