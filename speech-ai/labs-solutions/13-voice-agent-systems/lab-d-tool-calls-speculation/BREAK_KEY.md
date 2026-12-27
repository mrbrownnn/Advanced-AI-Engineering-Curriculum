# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; see LAB C.
600 scripted utterances in six equal categories; 500 need one booking. Eager at 200 ms and confirmation at
800 ms of silence. Services and detectors are simulated. The equal shares are a stress mix.

## Policies

| Cell | Stale bookings | Of these, late corrections | Pass@1 | Answer p50 | First response p50 | Turns with overlap |
|---|---|---|---|---|---|---|
| no eager start | 63 | 62 | 0.874 | 2,340 | 2,340 | 27 |
| preemptive | 90 | 84 | 0.808 | 1,740 | 1,740 | 50 |
| cancel (pipecat's rule) | 63 | 62 | 0.874 | 2,340 | 2,340 | 34 |
| confirmed (hold the call) | 74 | 73 | 0.848 | 1,990 | 1,990 | 45 |
| confirmed + filler | 74 | 73 | 0.848 | 1,990 | 1,040 | 115 |

**Hypothesis, part 1** ("stale commits fall to zero at a cost below 300 ms"): **failed.** Holding the
call until confirmation costs 250 ms against preemptive, which is within the limit. But 74 stale bookings
remain. A confirmed turn is a decision after 800 ms of silence, not knowledge. Corrections that
come later (600 to 2,500 ms here) meet a tool that already ran. Corrections inside the turn do
fall, from 6 to 1. The cancel rule gives 63, and it costs the full 600 ms head start for tool turns.
Waiting longer is the only setting here that comes close to zero: 46 at 1,200 ms and 7 at 2,000 ms of silence.
What remains needs another mechanism: a spoken confirmation, or a booking that can be undone.

"confirmed" has more stale bookings than "cancel" because it books 350 ms earlier, which leaves less time for a correction.

**Hypothesis, part 2** (mute increases missed corrections, CLM-029): it depends on the tool.

| Booking becomes real | Listen: stale, pass@1 | Mute: stale, pass@1 |
|---|---|---|
| at once (0.0) | 88, 0.816 | 88, 0.824 |
| half way (0.5) | 74, 0.848 | 88, 0.824 |
| at the end (1.0) | 65, 0.870 | 88, 0.824 |

If the tool books at once, listening prevents nothing. It is even slightly worse: a user who only adds a word
causes a second booking of the same city. This result follows from `effect_at`, which is an assumption. Measure it for your tool.

## Speculation ledger (cancel rule)

| Head start | q | f | Predicted saving per eager event | Measured | Waste |
|---|---|---|---|---|---|
| 100 | 0.97 | 0.00 | 97.2 | 67.9 | 0.03 |
| 300 | 0.87 | 0.00 | 259.7 | 203.7 | 0.13 |
| 600 | 0.77 | 0.85 | 71.4 | 66.0 | 0.88 |
| 1,000 | 0.74 | 0.85 | 111.3 | 66.0 | 0.89 |
| 1,800 | 0.71 | 0.84 | 198.0 | 66.0 | 0.89 |

- Short head starts: q counts guesses that the endpointer confirmed. Some of those turns were
  not over, the user came back, and nothing was saved.
- Long head starts: the formula assumes that the answer is not ready before the confirmation. An answer is ready after
  350 + 100 + 150 = 600 ms, so more head start saves nothing. Lesson 13.3 states this condition as TTFT + first chunk; TTFA belongs to it as well
  when the gate holds audio.
- f jumps from 0 to 0.85 between 300 and 600 ms. The tool call needs 350 ms. With a shorter head start it always
  arrives after the confirmation, and all three tool policies behave the same.

## BREAK answers

1. The early call goes out before the correction. Bookings: Rome, then Milan. Tool latency is negative.
2. See the table above.
3. Slow tool and tool that fails once, listening: 55 stale instead of 74. The booking becomes real
   later, so more corrections arrive in time. With mute it stays 88 in both. The price is 400 to 800 ms more until the answer.
4. The answer to the corrected request. The cancelled response had already sent its "end" or never started, so the
   gate waits for an "end" that belongs to the next answer and discards that answer.

**Filler:** first response falls from 1,990 to 1,040 ms, the answer stays at 1,990, and turns in which the
agent talks over the user rise from 45 to 115.
"Early calls" is above 0 also without eager starts (0.15). Those are calls on confirmed turns that were not over.
