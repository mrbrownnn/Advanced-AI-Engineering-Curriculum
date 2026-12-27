# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; see LAB C.
Callers and cue strengths are assumed. 400 synthetic turns per cell, delay 500 ms unless stated.

## The effective tau

The endpoint fires at end + stop + delay. The user's return is noticed at end + pause + start.
So a pause is a cut-off when pause >= delay + stop - start. With the default 0.2/0.2 the two debounces
cancel, and tau is the delay alone, while t_eot is 192 ms longer. Learners who put t_eot
into the formula predict half of the real rate:

| Typical callers | Measured P_cut | Predicted, effective tau | Predicted, tau = t_eot | Median t_eot |
|---|---|---|---|---|
| start 0.2, stop 0.2 | 0.315 | 0.320 | 0.160 | 692 |
| stop 0.1 | 0.470 | 0.456 | 0.233 | 596 |
| stop 0.4 | 0.160 | 0.162 | 0.075 | 884 |
| start 0.1 | 0.233 | 0.232 | 0.160 | 692 |
| start 0.4 | 0.583 | 0.580 | 0.160 | 692 |

The VAD sees 562 of 654 true pauses at the default, 649 with stop 0.1, and 273 with stop 0.4.
Pauses shorter than the stop debounce do not exist for it.

## BREAK answers

1. **Hesitant callers:** measured 0.588, predicted 0.657. The formula predicts too many cut turns, not
   too few. Correlation puts the long pauses into the same turns, and a turn can be cut only once
   in this count. P_cut is concave in p, so pooling callers raises the prediction. The formula is
   optimistic in another case: when p comes from the average caller and is applied to a
   hesitant one. The diagnostic hint of Lesson 13.2 ("if measured cut-offs exceed predicted
   ones, check whether pauses are correlated") points the wrong way for this pooled estimate.
2. **Background TV:** cut-offs fall from 0.315 to 0.255, because bursts keep the turn open. p95
   t_eot rises from 692 to 1,620 ms. The VAD sees 1,147 "pauses" where 654 exist, so the
   prediction (0.793) is useless: the pause data are not pauses of the user.
3. **start 0.1:** cut-offs fall from 0.315 to 0.233 with the same t_eot, because the VAD notices the
   user's return earlier. The price is that a clean 150 ms sound enters SPEAKING every time instead of
   never. That includes "no", which you want, and a cough, which you do not.
4. **Cue strength 0:** see below.

Telephony: dips raise the default cut-off rate from 0.315 to 0.427. One low window during the start
debounce resets the count, so the return is noticed late. A 250 ms word enters SPEAKING in 72% of
trials, against 100% when clean.

## Learned against fixed (typical callers, fast 100 ms, slow 1,200 ms)

| Cue scale | Learned | Fixed, equal median (292) | Fixed, equal mean (721-826) | Fixed, equal p95 (1,392) |
|---|---|---|---|---|
| 0 (no information) | 0.555 | 0.740 | 0.212 | 0.020 |
| 0.5 | 0.405 | 0.740 | 0.280 | 0.020 |
| 1.0 | 0.193 | 0.740 | 0.280 | 0.020 |
| 2.0 | 0.025 | 0.740 | 0.280 | 0.020 |

**Hypothesis (CLM-028): held at equal median in every row, including the row with no information.**
That makes the pre-registered test too weak. 60% of turn ends get the fast delay by design, so the
median is always the fast delay, and it does not see the 40% that wait 1,392 ms. At equal mean the
learned policy loses for scales 0 and 0.5 and wins from 1.0. At equal p95 it never wins
here. The answer therefore depends on cue strength, which this lab assumes and real data must supply.

Other populations at scale 1, acoustic+prosodic, cut-off rate: hesitant 0.343 (mean t_eot 779),
telephony 0.215 (719), filler-heavy 0.237 (718), TV 0.180 (1,083, p95 3,856).

- Dynamic delay, typical: 0.507 at mean 567 ms, from 0.583 at 492. It mostly acts as a longer
  fixed delay. For hesitant callers it learns per caller: 0.662 at mean 723. A fixed 500 gives 0.588 at 692,
  so here the adaptation does not pay either.
- Text: adding the text cue lowers cut-offs slightly (0.193 to 0.170), and text alone is worst
  (0.443). This does **not** contradict CLM-017, where text raised premature detections. Here the text
  score is an independent cue by assumption. Real text can look complete in the middle of a turn.
