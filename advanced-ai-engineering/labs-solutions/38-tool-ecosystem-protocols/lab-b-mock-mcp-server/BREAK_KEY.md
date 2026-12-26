# LAB B — Instructor / BREAK Key

Open only after the learner submits.

## Planted bug

`starter/bugged_cache.py` resets an entry's timestamp on every cache hit. The TTL
then counts from the last **read**, not from the **fetch**. A list read more often
than once per TTL is never fetched again. Every single answer looks normal.

Fix: keep the fetch time (or the expiry) fixed; do not write on a hit.

Measurements (swap it in for `cache.py`, run `run_staleness.py`; stale-read
fraction, TTL 300 s, reads every 30 s on average):

| Change rate | correct | bugged |
|---|---:|---:|
| 1/hour | 0.036 | 0.986 |
| 1/10 min | 0.190 | 0.993 |

With reads every 600 s: 0.012 vs 0.020 and 0.060 vs 0.104, so sparse traffic nearly
hides it. A subscription also hides it until a notification is lost: with 20% loss,
0.007 vs 0.182 (1/hour). The short TTL test with one read and one expiry passes on
both versions.

## Reference results (8 seeds; simulation)

Periodic re-fetch, TTL 300 s:

| Change rate | formula | constant rate | bursty (5 edits within 30 s) |
|---|---:|---:|---:|
| 1/day | 0.0017 | 0.0017 | 0.0004 |
| 1/hour | 0.0405 | 0.0411 | 0.0089 |
| 1/10 min | 0.213 | 0.215 | 0.053 |

- CLM-058: the match under constant rate follows from the assumptions. Under bursty
  changes at the same mean rate the formula is **too high by about 4 to 5 times**.
- Lazy cache (fetch only on an expired read): below the formula. At 1/10 min:
  0.190 (reads every 30 s) and 0.060 (every 600 s). A copy fetched on the read
  itself is never stale, so sparse traffic is fresher than the formula says.
- Push (subscription, reads every 30 s), 1/10 min: 0.0018 (delay 1 s), 0.041 (delay
  30 s), 0.038 (delay 1 s, 20% loss). CLM-068 held under these assumed delays and
  losses; it is a consequence of them, not a measurement of a real server.
- Notify-to-refresh (change to next re-fetch, reads every 30 s): push 30 s at 1 s
  delay, about 55 s at 30 s delay or 20% loss; lazy TTL about 168 s. The client
  re-fetches on the next read, so the read gap dominates the push figure.
- Ordering: mean reusable tokens 20,286 deterministic, 326 shuffled (most
  reshuffles change the first tool).
- Pin: description edit detected by the hash; registry version unchanged.
- Schema: optional `lang` and higher maximum input-compatible; required `lang` and
  narrower enum not. Added required `next_cursor` output: compatible with an open
  old schema, not with `additionalProperties: false`.
- Dropped write: idempotency key and verification both end with 1 effect; with
  neither, the client reports the effect as unknown and does not retry (1 effect).

## Limits to expect in a good report

The transport has no real stream; a "drop" is an exception after the server ran.
The mock never loses a request before commit unless the learner's `verify` says so.
A subscription without a TTL fallback stays stale after a lost notification until
the TTL expires; here the TTL still runs.
