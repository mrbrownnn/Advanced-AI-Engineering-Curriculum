# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. The decoder is simulated and its error rates are
assumed (`toy_longform.Assume`). None of these numbers describes Whisper.

## Planted bug

`starter/bugged_transcribe.py` sets `prompt_reset_since = len(all_tokens)` *before* it
appends the current window's text. After a window kept above temperature 0.5, the older
history is dropped as intended, but the hot window's own text goes to the next window. That
is the text the reset exists to hold back (Lesson 6.5). Fix: append first, then reset.

| 16 files, `Assume(loop_beam=0.95)` | Correct loop | Bugged loop |
|---|---|---|
| windows after a window kept above 0.5 | 63 | 64 |
| of these, with a non-empty prompt | 0 | 64 |
| WER | 0.177 | 0.177 |

- The log column is `prompt_tokens` in the row *after* a row with temperature > 0.5.
- WER does not see it. At the default rates no window in these files is kept above 0.5, so
  the bugged path never runs. A clean default run is not evidence that the loop is right.
- The toy only penalizes a *repetitive* prompt, and hot text is usually not repetitive. So
  the toy says nothing about how much this bug costs on a real model.

## Reference results (6 timelines of 20 min, guards on, context on)

| Beam, VAD | WER | Silent-region words inserted | Short replies lost | Insertions per window, no-speech > 0.6 | otherwise |
|---|---|---|---|---|---|
| 1, off | 0.053 | 74 | 6/110 | 14/57 = 0.25 | 60/202 = 0.30 |
| 5, off | 0.047 | 85 | 4/110 | 43/65 = 0.66 | 42/194 = 0.22 |
| 5, 0.3 | 0.040 | 10 | 6/110 | too few windows | 7/127 = 0.06 |
| 5, 0.5 | 0.041 | 0 | 30/110 | too few windows | 0 |
| 5, 0.7 | 0.049 | 0 | 84/110 | none | 0 |

**Part 1, insertions concentrate in windows with high no-speech probability: not supported
as stated.** The rate is three times higher for beam 5 and slightly *lower* for beam 1.
Beam does not change the assumed invention rate, so the difference between the two is
sampling noise from 6 files. In both, half or more of the inserted words come from windows
*below* the threshold. These windows hold speech and one long pause. A guard on a
whole-window probability cannot see them.

**Part 2, VAD lowers silent insertions and raises short-reply deletion: holds here.**
85 to 10 to 0 inserted words, and 4, 6, 30, 84 of 110 short replies lost. The direction
follows from assumed VAD scores in which short replies score lower than long talk. Only the
size of the trade is a result. The shape is the lesson: WER moves by less than 0.01 while
three quarters of the short replies disappear.

**Part 3, every window with a cancelled retry is also skipped: holds, 0 exceptions.** This
is logic, not measurement (Lesson 6.6). It needs both decisions to use the same thresholds.

The skip rule threw away 1 reference word in total here. Isolated windows with little speech
are rare in these timelines, so do not generalize.

## An invented phrase that passes every guard

"thanks for watching": ratio 0.70, average log-probability -0.23, no-speech 0.99. The skip
is blocked by the confident log-probability. Raising the logprob threshold far enough to
catch it would also discard confident quiet speech.

## Loop control

Guards off, beam 5, context on: WER 0.108 against 0.047 with guards on, with 7 kept windows
of ratio above 2.4. Context off with guards off: 0.076 and 2 such windows. The extra loops
follow a repetitive prompt, by assumption (`loop_after_loop`). Loops with few repeats stay
below 2.4 and pass.

## Ablation in Table 7 order (16 files, simulated)

| Step | Mean WER | Change, 95% interval | Files worse |
|---|---|---|---|
| greedy only | 0.1095 | | |
| + beam search | 0.0630 | -0.0465 [-0.0696, -0.0262] | 2 |
| + temperature fallback | 0.0607 | -0.0023 [-0.0051, -0.0006] | 0 |
| + no-speech skip | 0.0606 | -0.0001 [-0.0004, +0.0002] | 2 |
| + previous text | 0.0555 | -0.0051 [-0.0069, -0.0032] | 1 |
| + initial timestamp constraint | 0.0467 | -0.0088 [-0.0133, -0.0045] | 0 |

The effects follow from the assumed rates, so a match or a mismatch with the paper means
nothing. What carries over is the method: paired files, an interval, and the count of files
that got worse. Order matters too: beam search came first and removed most loops, so little
was left for fallback to fix.
