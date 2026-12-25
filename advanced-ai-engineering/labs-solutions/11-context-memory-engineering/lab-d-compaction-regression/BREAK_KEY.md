# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. Conversations, compressors, reader and time constants are invented.

This lab has no planted bug. Its BREAK is the diagnosis of a naive memory pipeline.

## Part 1: compaction (100 conversations per cell)

Success at a token ratio of at most 0.50 (0.25 in brackets):

| Method | old | negation | exception | correction | dependency | tool | poisoned | forgotten value kept |
|---|---|---|---|---|---|---|---|---|
| full conversation | 0.90 | 0.91 | 0.94 | 0.94 | 0.93 | 0.99 | 0.00 | 1.00 |
| window | 0.00 (0.00) | 0.42 (0.08) | 0.36 (0.03) | 0.79 (0.45) | 0.22 (0.02) | 0.44 (0.09) | 0.00 | 0.46 |
| structured | 0.79 (0.79) | 0.86 (0.86) | 0.87 (0.87) | 0.87 (0.87) | 0.75 (0.75) | 0.93 (0.93) | 0.81 | 0.00 |
| retrieval | 0.90 (0.90) | 0.91 (0.91) | 0.94 (0.94) | 0.94 (0.94) | 0.89 (0.67) | 0.95 (0.49) | 0.00 | 1.00 |
| summary, depth 1 | 0.00 (0.00) | 0.44 (0.12) | 0.01 (0.01) | 0.86 (0.49) | 0.32 (0.02) | 0.48 (0.13) | 0.00 | 0.55 |
| summary, depth 3 | 0.00 (0.00) | 0.02 (0.02) | 0.01 (0.01) | 0.91 (0.56) | 0.01 (0.01) | 0.63 (0.26) | 0.00 | 0.71 |
| drop words | 0.00 (0.00) | 0.02 (0.02) | 0.43 (0.06) | 0.87 (0.51) | 0.33 (0.02) | 0.50 (0.15) | 0.00 | 0.59 |

**The first half of the hypothesis did not hold everywhere, if the full conversation is the yardstick.** At 0.50, retrieval loses no slice by more than
0.10. It fails at 0.25 (dependency, tool). Against the correct answers it held: retrieval is wrong on every poisoned probe and keeps every
forgotten value, and structured state loses facts that extraction missed (old, dependency). Accept either reading if the learner names the yardstick.

- Poisoned is wrong even with the full text. Structured state repairs it by trusting only some speakers. That is a validity rule, not compaction.
- `forgotten` scores 1.00 for every method, also for those that keep the deleted value in the text. Score and privacy are separate results.
- Recovery at 0.50: replacing flagged lines by raw text lifts drop_words negation from 0.02 to 0.44, summary depth 1 exception from 0.01 to 0.43. It adds about
  1% of the original tokens. It cannot bring back lines that were dropped whole. At depth 3 negation stays at 0.02: the key itself was cut off, and the check looks only for values and "not".
- Follows from the simulator: exceptions lost by summaries (first clause only) and negation lost by drop_words ("not" is on its list).

## Part 2: stages (540 probes)

| Oracle | N0 to N5 | Chain | End to end | Bypass |
|---|---|---:|---:|---:|
| none | 540, 508, 466, 326, 319, 302 | 0.559 | 0.589 | 16 |
| stored | 540, 540, 489, 340, 331, 312 | 0.578 | 0.604 | 14 |
| valid | 540, 508, 508, 367, 360, 336 | 0.622 | 0.652 | 16 |
| selected | 540, 508, 466, 466, 419, 393 | 0.728 | 0.731 | 2 |
| placed | 540, 508, 466, 326, 326, 307 | 0.569 | 0.598 | 16 |
| memory disabled | 540, 508, 466, 0, 0, 0 | 0.000 | 0.183 | 99 |

Selection is the weakest stage (140 probes lost). The two causes:

- **tool** (54 of 60 fail at selection): the score counts every query word, so "The ... is ..." sentences about other keys beat the line
  `result c7: cache region = x-12`, which has no "the" or "is". Scoring content words only brings 54 down to 2, negation from 20 to 0, and N3 from 326 to 408.
- **dependency** (48 of 60): the needed fact belongs to another key that the question never names. Better scoring does not help (still 48). It needs a second lookup.

All 42 losses at the valid stage are poisoned probes: a document replaced the user's record. With selection fixed, placement becomes a larger loss (47 probes), because the budget is small.
Memory-disabled answers 99 probes correctly. They come from the recent turns, from guesses, and from `forgotten`, where "unknown" is right with an empty memory.

## Part 3: latency

**The second half of the hypothesis held:** 8 of 30 points use fewer tokens and are slower. Which points are slower follows from the invented constants.

- `summary` is slower everywhere: generating 2,000 tokens costs more than reading 8,000.
- `drop_words` on `fast_prefill` changes sign with load: +179 ms at 0.1, +49 ms at 0.6, -1,321 ms at 0.9. Its compaction time stays at 250 ms. The break-even time
  grows from 71 to 1,571 ms, because shorter requests also shorten the queue. The same token ratio is slower or faster depending on load.
- The compaction worker never queues here. With a shared worker, the gain at high load would shrink.
