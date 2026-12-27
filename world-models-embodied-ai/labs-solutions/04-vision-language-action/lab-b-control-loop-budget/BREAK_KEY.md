# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; see Lab A.

## Simulated budget (illustrative times, 600 calls per cell)

Nothing here is a measurement of a real model. The results follow from the constants in
`simulated.py`.

| Overlapped unless noted | p95 call | f_max at p95 | Late chunks/min at 8 Hz | at 10 Hz | Max age at 8 Hz | at 10 Hz |
|---|---|---|---|---|---|---|
| tokens, H=1 | 181 ms | 5.5 Hz | 362 | 362 | 0.32 s | 0.29 s |
| tokens, H=4 | 542 ms | 7.4 Hz | 34 | 124 | 1.09 s | 0.99 s |
| tokens, H=8 | 1021 ms | 7.8 Hz | 5 | 62 | 2.12 s | 1.92 s |
| tokens, H=16 | 1979 ms | 8.1 Hz | 1 | 29 | 4.17 s | 3.77 s |
| tokens, H=8, blocking | 1021 ms | 7.8 Hz | 32 | 35 | 2.12 s | 1.92 s |
| head, H=8 | 153 ms | 52.2 Hz | 0 | 0 | 2.00 s | 1.60 s |
| head, H=8, late start | 153 ms | 52.2 Hz | 3 | 4 | 1.16 s | 0.96 s |

**Hypothesis: held only in a narrow band of rates.**

- At 5 Hz it is wrong: one-step token decoding already meets the p95 deadline (f_max 5.5 Hz).
- At 8 Hz it holds: one step misses every deadline. The mean times ask for a chunk of 3, but at
  p95 only H=16 reaches 8 Hz, with actions up to 4.17 s old.
- At 10 Hz and above it is wrong again: no token chunk is enough. Each action costs
  7 x 15 = 105 ms of decoding, so the rate can never pass 1 / 0.105 = 9.5 Hz for any H.
- "A continuous head has shorter staleness" depends on the schedule. If the next call starts
  with the current chunk, the head's actions are almost as old as the token chunk's (2.00 against
  2.12 s at 8 Hz). The chunk length sets the age. The head's short call lets the next call
  start later, and that is what brings the age down to 1.16 s.
- The late start uses the p95 call time as its lead, so about 5% of chunks are late by design.
  A larger lead trades age for fewer late chunks.

**Knowledge check of Lesson WM4.4.** At 10 Hz with the fast object, one-step tokens miss every
deadline and still have the smallest error, 16.2 mm. The head with H=4 and a late start has
18.8 mm, the head with H=8 started early 142.3 mm, and the token chunk with H=8 172.9 mm. The policy here is ideal
and knows its own delay, so this error is only the cost of old observations. Jerky motion from
idle time is not part of it. At 20 Hz the head with H=4 is best (9.1 mm).

## BREAK, simulated at 8 Hz

| Change | tokens H=8: p95, late/min | head H=8 late start: p95, late/min |
|---|---|---|
| base | 1021 ms, 5 | 153 ms, 3 |
| second camera (532 tokens) | 1070 ms, 14 | 204 ms, 3 |
| other job in 10% of calls | 1828 ms, 10 | 272 ms, 3 |
| token time x0.5 (assumed) | 542 ms, 0 | no change |

The second camera adds about the same milliseconds to both, a small share for tokens and a
large one for the head. The other job hides from the median and shows at p95 and max. The head's
late count stays at 3 because the lead was refitted to the new p95; its age pays instead (1.16
to 1.31 s). Faster tokens remove the late chunks but leave the age near 2 s.

## Stand-in, one real run on a shared Apple CPU (untrained toy, 120 calls per cell)

| Cell | prefill p50 | action p50 | total p50 / p95 / max |
|---|---|---|---|
| 1 camera, tokens, H=1 | 4.9 ms | 2.5 ms | 12.9 / 17.1 / 19.0 ms |
| 1 camera, tokens, H=8 | 5.1 ms | 20.6 ms | 31.7 / 46.9 / 69.4 ms |
| 1 camera, head, H=1 | 3.9 ms | 3.2 ms | 12.3 / 17.1 / 18.1 ms |
| 1 camera, head, H=8 | 4.0 ms | 4.8 ms | 13.9 / 19.7 / 24.8 ms |
| 2 cameras, tokens, H=1 | 12.2 ms | 2.9 ms | 25.0 / 29.4 / 39.6 ms |
| 2 cameras, head, H=8 | 12.4 ms | 6.7 ms | 29.3 / 36.2 / 47.9 ms |

Expect other milliseconds; other programs were running. What should repeat:

- Token action time grows about 8 times from H=1 to H=8. Head time grows much less.
- For one action the head is not cheaper: 10 passes against 7. Its gain comes from the chunk.
- Capture and preprocessing were about 40% of a one-step call here. Timing only the model misses them.
- The prefix is 276 and 532 tokens, exactly as the formula says.
- At a controller rate equal to f_max at p95, about 5% of chunks are late. That is what p95 means.
- The first call was not reliably slower. The stand-in's weights are already in memory, so this
  is not a test of a cold checkpoint.
