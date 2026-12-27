# LAB D — Instructor Key

Open only after submitting the lab report. This lab has no planted bug; labs B and C do. Numbers
come from the reference run on synthetic audio and simulated links.

## Hypothesis, clause by clause

**Cutoffs fall and L_end rises with T_s: held.** Energy VAD, 60 turns x 3 seeds:

| T_s | 0.2 | 0.3 | 0.5 | 0.8 | 1.2 s |
|---|---|---|---|---|---|
| Turns cut off | 0.794 | 0.617 | 0.278 | 0.061 | 0.006 |
| Mean L_end | 0.386 | 0.476 | 0.686 | 0.986 | 1.376 s |
| Budget T_s + f + t_f | 0.380 | 0.480 | 0.680 | 0.980 | 1.380 s |

The direction follows from the rule: a longer timeout can only pass more pauses. The size follows
from the assumed pauses (median 0.25 s, up to four per turn), so it must not be quoted for real callers.
The smoothed VAD cuts off about the same share and is 0.03 to 0.06 s slower than its budget, because old
speech frames stay in its average. The budget lacks that term. For at most 2% cutoffs only T_s = 1.2 s qualifies.

**Underruns vanish once B exceeds the measured-arrival bound: held, by definition, for the
utterance that was measured.** It is not a promise for the next one. B as the 95% quantile of other
utterances left gaps in 3.0% (jitter 30 ms), 8.0% (bursts), 6.5% (TCP), 7.0% (UDP) and 6.5% (rho 1.2) of
the held-out utterances. About 5% is what a 95% quantile buys.

**"About 3 frames of hold": the count held, the time did not.** Three complete frames stay
back. But a frame counts as complete only when the next packet shows a new timestamp, so
frame i leaves when packet i + 4 arrives: 80 ms for 20 ms packets, not 60 ms. Lesson 11.7 gives both
numbers: 60 ms after the frame completes, 80 ms after its packet arrives. The reference gave the same releases as `JitterBuffer` at the pinned commit on
3,000 random packet sequences with loss and reordering, one packet per frame.

**"Does not change with injected jitter": failed.** The rule never changes, but the wait does:

| Mean jitter | 0 | 10 | 20 | 40 | 80 ms |
|---|---|---|---|---|---|
| Mean wait in the reorder buffer | 80 | 81 | 86 | 107 | 156 ms |
| 95% quantile | 80 | 105 | 137 | 210 | 302 ms |
| Adaptive target | 20 | 40 | 72 | 132 | 253 ms |

Once jitter is larger than the packet period, packets arrive out of order, and every frame behind a
late packet waits. That is a side effect and not a chosen delay. The adaptive target rises
because it estimates jitter. It is a toy version, so its values are not NetEq's. At 80 ms, 101 frames
were never released, against 4 that simply remain in the buffer at the end.

## Breaks

- **Echo (T_s = 0.5 s):** at -20 dB and below nothing changes. At -10 dB the mean L_end goes from 0.69 to
  3.33 s and 17% of turns get no endpoint before the next turn; at 0 dB 3.44 s and 27%. The effect is a threshold:
  the leak either crosses the VAD level or it does not. The mean leaves out the missed turns, so report both.
- **Bursts:** the constant-rate formula with 3 x mean jitter leaves gaps in 16% of utterances. The mean
  jitter does not describe bursts. The measured rule raises B from 0.23 to 0.32 s and leaves 8%.
- **TCP and UDP, 2% loss:** TCP loses nothing and has a mean gap of 7 to 8 ms per utterance. UDP has gaps near 0 and
  loses 0.53 chunks per utterance, which must be concealed. Neither is free.
- **Slow TTS, rho 1.2:** the formula needs B = 1.43 s on average (it grows with length) and still leaves gaps in
  41.5%, because it has no term for uneven generation. One fixed measured B is 2.15 s, which short
  replies pay too. For 8 s at rho 0.5 the formula gives t_0 + t_n + J, with no length term.
- **Lost packet 30:** frame 26 leaves 320 ms after it arrived, which is 16 packets, as in the Lesson. Frame 29 **did
  arrive** and is never released: packet 30 would have completed it, and the overflow drops it. One lost
  packet costs two frames.

## Text wait and state

- TTFA at 8 words/s: 1.88 s on average for a sentence, 0.68 s with two words of lookahead. A splitter that takes
  "Dr." as a sentence would look faster and would speak a fragment.
- Toy decoder: symbol error in the first 8 symbols of a turn is 0.131 with a reset and 0.005 with carried state.
  Later symbols: 0.009 and 0.004. The mechanism is a lost estimate of a constant channel offset, which the toy
  has by construction. The direction is therefore assumed; what the run shows is that the damage stays at the onset.
