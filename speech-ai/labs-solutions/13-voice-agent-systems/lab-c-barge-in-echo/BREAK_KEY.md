# LAB C — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_playout.py` computes `played_ms` as wall time since the reply started. That equals
the audio played as long as the reply plays without a gap. After a false interruption the
reply pauses for about 2 s and then goes on, and the pause is counted as heard audio. If the user
then really interrupts, the history keeps words that nobody heard.

| 14 replies, AEC, 200 ms | History | Recording |
|---|---|---|
| interrupt | 6 and 4 words | 6 and 4 |
| slam then interrupt | 14 and 14 | 9 and 8 |

The audio itself is right, because playback uses its own cursor. A test with one interruption
passes. The error needs a false stop, a resume and a second stop, so it appears in 2 of 14
replies here (11 words). Without AEC at 200 ms, where false stops are constant, it is 80 words.

Shortest route: print (history, recording) next to the event log. All wrong replies contain a
"resume". Fix: report the playback cursor. Subtracting the paused time also works, but
it must then handle the buffer that still drains without a flush.

## Reference run (14 synthetic replies per cell, bug fixed)

| Cell | False stops per min | Completed without interruption | Real stops | L_stop = detect + cancel + flush |
|---|---|---|---|---|
| no AEC, 200 ms | 145.9 | 0/8 | 2/6 | 260 = 200+60+0 |
| no AEC, 500 ms | 39.6 | 0/8 | 3/6 | 460 = 400+60+0 |
| AEC, 200 ms | 12.5 | 6/8 | 6/6 | 260 = 200+60+0 |
| AEC, 500 ms | 2.4 | 8/8 | 6/6 | 560 = 500+60+0 |
| AEC, 200 ms + 2 words | 1.2 | 7/8 | 6/6 | 660 = 600+60+0 |
| AEC, 200 ms, no flush | 11.4 | 6/8 | 6/6 | 660 = 200+60+400 |
| AEC, 200 ms, no resume | 20.1 | 2/8 | 4/6 | 260 = 200+60+0 |
| reference 60 ms late | 106.3 | 0/8 | 2/6 | 260 = 200+60+0 |
| no double-talk rule | 15.1 | 6/8 | 6/6 | 260 = 200+60+0 |
| loud speaker, gain 1.5 | 16.2 | 6/8 | 5/6 | 260 = 200+60+0 |

History error and orphan time are 0 in every cell of the reference.

**Hypothesis.** Part 1 held: without AEC no reply was ever completed. Part 2 held only in part.
Quiet replies have no false stops with AEC at 200 ms, but the script still gives 12.5 per minute from
"mm-hm", coughs and slams. "Near zero" needs 500 ms (+300 ms of L_stop) or two words
(+400 ms). AEC removes echo. It does not remove other sounds.
The rates depend on how dense the script is; compare cells, do not quote the numbers.

- "No AEC, 500 ms" shows L_stop 460, which looks better than its 500 ms guard. The echo had
  already started the run before the user spoke. Few real stops are counted, because the agent had stopped itself.
- "Mean L_stop" covers only the replies that a real interruption stopped. Read it with the real-stops column.

## BREAK answers

2. **Late reference:** the echo path lies outside the 256 taps (32 ms). The filter runs, reports no
   error, and removes nothing. Log the ratio of mic to residual level during agent speech: it stays near 0 dB.
3. No double-talk rule, or a loud speaker: false stops now appear in the quiet replies (2 each),
   which had none. These are echo.
4. The Geigel rule compares peaks and misses part of the double talk. Relative filter error is
   about 0.08 in quiet replies and jumps to between 1 and 5 after interruptions. The next
   reply starts with a wrong filter. In the "AEC, 200 ms" cell one "mm-hm" reply stops at 420 ms,
   although the "mm-hm" comes at 1,600 ms: that stop is echo. When "mm-hm" replies follow quiet
   ones, they stop at 1,800 ms, on the backchannel itself.

Reversing the column order of X changes nothing in the output: the learned weights are
simply reversed. Do not mark it as an error.
