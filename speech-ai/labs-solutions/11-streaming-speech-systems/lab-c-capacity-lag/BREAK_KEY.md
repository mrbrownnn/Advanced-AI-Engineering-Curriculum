# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. Numbers come from the reference run. All times are
simulated from `load.py`, except the encoder timing at the end.

## Planted bug

`starter/bugged_session.py` trims the audio buffer but passes **all** committed text of the session
as the decoder prompt. The prompt grows by 2.5 words per second for as long as the meeting
lasts. The fix is to limit it:

```python
work = {"decoded": self.buffer_words, "prompt": min(self.committed_words, PROMPT_LIMIT)}
```

- One stream at C = 1 s: mean service time in the last quarter is 2.9 times that of the first
  quarter (test suite, first minute left out). The reference stays within 5%.
- `t_e` is flat. Only `t_d` moves, while the number of words in the buffer is bounded. In `load.py`,
  `t_d` has one other input: the prompt.
- `buffer_s` never passes 16 s, so the dashboard shows a healthy trim. The bug is
  a leak in a part of the state that nobody plotted.
- With the bug, two streams at C = 1 s reach a fitted lag slope of +0.33 s/s and a p95 lag of 386 s. That
  looks like saturation. The stream that is alone tells the difference.

## Capacity and slope

| C | RTF | Predicted N_max (0.8) | Load at N_max + 1 | Slope there: predicted, simulated | Largest flat N |
|---|---|---|---|---|---|
| 0.25 s | 0.790 | 1 | 1.58 | 0.580, 0.583 | 1 |
| 0.5 s | 0.398 | 2 | 1.19 | 0.194, 0.195 | 2 |
| 1.0 s | 0.201 | 3 | 0.81 | 0, 0.000 | 4 |
| 2.0 s | 0.102 | 7 | 0.82 | 0, 0.000 | 9 |

**Hypothesis: held in part.**

- The slope follows max(0, R - 1) wherever R > 1. This follows from first-come-first-served service and fixed-size
  updates, so it checks the simulator more than the world.
- "Slope R - 1 at N_max + 1" is false for long chunks. One stream above a 0.8 target is not yet
  above 1. At C = 1 s the lag first grows at N = 5 (R = 1.01, slope 0.008), at C = 2 s at N = 10.
- "Within one stream of the formula" fails at C = 2 s: 9 against 7. The formula is an admission limit
  with headroom, not an estimate of the point of collapse. The headroom buys little here because the
  simulated times vary by only 10% and streams are evenly paced.
- The floor is sensitive. The README example has RTF 0.200 and N_max 4. Here RTF is 0.201 and N_max is 3.
- Lag against **display** time rises more slowly: (R - 1)/R. At R = 1.58 it is 0.369 and not 0.583.
  Learners who plot against the time of display will report a wrong R.

## Other breaks

- **No trimming, one stream:** mean t_d 2.73 s, service growth 5.9 times, 2,300 s of lag at the end.
  Diagnosis "leak". One stream too many with the healthy session: "saturation".
- **VAD gate, 3 streams, 60% speech, C = 0.5 s:** offered load falls from 1.09 to 0.76 and the slope from
  0.091 to 0.001. The p95 lag is still 3.0 s: when all three talk at once the load is 1.19 for a while.
- **Batching, C = 1 s:** at N = 8 (nominal load 1.6) batches of up to 8 with no wait turn a slope of 0.61
  into 0 with p95 lag 0.72 s. At N = 2 nothing ever joins, so a wait of 0.3 s adds exactly 0.30 s to the
  median. At N = 4 a wait of 0.1 s raises the median from 0.28 to 0.40 s with the same p95 (0.48 s). A busy device
  forms batches by itself. The result depends on the assumed 35% batch cost.
- **Client that takes all waiting audio:** at nominal load 1.6 and 3.2 the slope is 0 and the mean lag settles at
  0.50 and 1.29 s. The chunk grows until the load is 1. This client never produces the signature of
  Incident 11.1. Alert on the effective update interval instead.

## Encoder timing (real, author's laptop CPU, one thread, small random network)

A 2 s buffer took 0.3 ms as is and 21.2 ms padded to 30 s. A 29 s buffer took 20.9 and 21.8 ms.
Capacity planned from the short unpadded input would be wrong by about 70 times. The ratio
depends on the network and the machine; learners report their own.
