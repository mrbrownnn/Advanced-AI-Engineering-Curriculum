# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. All numbers are from the reference run of the shipped seeds.

## Planted bug: `starter/bugged_cache.py`

On a miss, the cache reads a replica and stores the entry with the snapshot the *request asked for*
(`min_snapshot`), not the snapshot the replica *actually served*. If the replica lags, the entry holds v7 but says v8.

- The miss itself is honest: `complete` is False. Every later hit says `complete=True` and returns v7 until the TTL ends.
- Nothing crashes, the hit rate looks good, and a test with a fresh replica passes.
- This is the README's "refill from a lagging replica" (Lesson 10.2, step 3), hidden behind a version check that
  looks correct.

**Fix:** store `Entry(version, version, now)`. In this model the version doubles as the snapshot id. In a real system
the replica must return the snapshot it served.

**How to find it:** probe R2 directly and through the cache at the same instant.

| `run_freshness.py` (500 events, 120 s window) | with the defect | fixed |
|---|---:|---:|
| cache path first fresh, p50 / p95 (s) | 69.0 / 75.0 | 14.0 / 36.0 |
| R2 direct, p50 / p95 (s) | 13.9 / 35.9 | 13.9 / 35.9 |
| stale fraction, cache path | 0.5373 | 0.1386 |
| stale fraction, R2 direct | 0.1386 | 0.1386 |
| answers labelled complete but old | 27,081 | 0 |

Index lag predicts equal values on both paths, so index lag is refuted as the cause. The step near one TTL
(60 s) after the write points at the cache entry.

## Convergence (1,000 histories, deliveries at most 60 s late)

Wrong final states:

| Tombstone retention | atomic | check-then-write | last-writer-wins |
|---|---:|---:|---:|
| forever, no races | 0 | 0 | 360 |
| forever, races | 0 | 11 | 365 |
| 5 s, no races | 63 | 63 | 360 |
| 20 s, no races | 32 | 32 | 360 |
| 40 s, no races | 4 | 4 | 360 |
| 60 s, no races | 0 | 0 | 360 |

- Check-then-write looks perfect until two workers overlap. A test without concurrency cannot reveal it.
- With early collection the atomic rule fails too: every wrong state is a resurrected document.
  The rule needs the tombstone to compare against.
- Last-writer-wins serves an older version at some point in 993 of 1,000 histories, although only 360 end wrong.

## Hypothesis

- "Acknowledgement precedes visibility in at least one case": held, in 500 of 500 events. This is by construction:
  refresh time is added after the write. The size of the gap is the informative part (ack p95 14.5 s, R2 p95 35.9 s).
- "Atomic rule with retained tombstones converges under every order": held. It follows from the rule, and the tests
  confirm the implementation. It fails when "retained" is dropped.
- "A baseline fails at least one trace": held.

## Expected answers

- Shortest safe retention in the sweep: 60 s. In this generator versions are 10 s apart, so a late older version can
  arrive up to about 50 s after the delete. 40 s still loses 4 documents.
- Trace (b): the retry at 45 s meets "no record" and is accepted. Retention must exceed 45 s.
- Rollback: re-sending v5 after v6 is STALE. The source must issue the old content as v7. Recovery time runs from the
  decision to roll back until v7 is visible on every path, including the cache.
- Random delays decide the counts. The zeros in the atomic column hold for any correct implementation.
