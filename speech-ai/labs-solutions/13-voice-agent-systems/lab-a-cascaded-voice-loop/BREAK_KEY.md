# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; see LAB C.
All latencies are simulated from `services.Profile` (sigma 0.3, load sigma 0.25, 100 callers
per cell, the same callers and service seed in every cell).

## Reference run

| Cell | Cut of 100 | p50 | p95 | Sum of stage p50 | Sum of stage p95 | eot + chunk - ttft (p50) |
|---|---|---|---|---|---|---|
| base: tau 500, sentence | 20 | 1,530 | 1,971 | 1,518 | 2,110 | 433 |
| tau 250 | 55 | 1,329 | 1,721 | 1,282 | 1,893 | 197 |
| tau 800 | 3 | 1,856 | 2,336 | 1,827 | 2,464 | 740 |
| clause | 20 | 1,388 | 1,680 | 1,358 | 1,917 | 273 |
| tau 250 + clause | 55 | 1,168 | 1,397 | 1,111 | 1,685 | 25 |
| tau 250 + clause + slow LLM | 55 | 1,516 | 1,901 | 1,461 | 2,252 | **-324** |
| fast LLM (150) | 20 | 1,357 | 1,630 | 1,318 | 1,785 | 633 |
| slow LLM (700) | 20 | 1,876 | 2,583 | 1,867 | 2,677 | 84 |
| TTS does not stream | 20 | 2,013 | 2,452 | 1,966 | 2,654 | 433 |
| long first sentence | 20 | 2,110 | 2,752 | 2,123 | 2,907 | 1,039 |
| long first sentence, clause | 20 | 1,670 | 2,196 | 1,667 | 2,511 | 583 |
| cold LLM, 10% of turns +2 s | 20 | 1,580 | 3,665 | 1,531 | 3,937 | 420 |
| network +150 ms each way | 20 | 1,830 | 2,271 | 1,818 | 2,410 | 433 |

**Hypothesis, part 1** (endpointing plus first chunk exceed TTFT at p50): held in the base cell
and in most others, and **failed** with a short timeout, clause chunks and a slow LLM. With the
default LLM the same settings are nearly a tie, 25 ms. It is a claim about one configuration. In this lab it
follows from the assumed profile, so only a real stack can support it.

**Hypothesis, part 2** (p95 turn exceeds the sum of stage p50s): held in all 13 cells. It is
a weak claim. Any spread in the stages makes it true. The more useful result is that the
sum of stage p95s is always too high (2,110 against 1,971 in the base cell), because
stages are rarely slow in the same turn. It is not a bound in general; strongly correlated
stages can bring the two together.

## BREAK answers

1. Long first sentence: the chunk stage grows from 283 to 889 ms. Clause chunks bring it to 432.
   TTFT does not change. Without TTS streaming the growth would also reach the TTFA stage.
2. Cold LLM: p50 moves by 50 ms, p95 by 1,694 ms. A median dashboard does not show this problem.
3. Network: +300 ms, 150 on the uplink of the last window and 150 on the downlink of the first
   audio. Loops that start the clock at the server or at the endpoint miss half of it.
4. An unowned LLM task fails `test_cancel_stops_every_stream` and
   `test_a_failing_stage_stops_the_others`. In production it keeps paying for tokens, holds
   a decode slot, and may push audio of an old turn into a new one.

## Expected answers

- Removing up to 300 ms from one stage in the base cell lowers p50 by 300 (endpointer), 257
  (TTFT), 245 (chunk) and 109 ms (TTFA). The last three hit the floor of the stage in some or all turns.
- "tau = 250 costs nothing" is wrong: cut-offs rise from 20 to 55 of 100 turns.
- Survivor bias: a cut turn has no latency, so tau = 250 is timed on the 45 callers with few or
  short pauses. A fair comparison uses the callers that neither setting cuts, or gives cut turns a cost.
- On real hardware the device and server clocks differ. Measure at the client, or estimate the
  offset from round trips, before you subtract times across machines.
- Without lookahead in the chunker, 8 tokens at 40 tokens/s need 7 gaps, 175 ms, not 200 ms.
  Lesson 13.1 uses n/v, which is right for a chunker that waits for the next token.
