# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug. All numbers are from regression toys on
synthetic audio: 24 test clips, 8 unseen speakers, 3 unseen texts. Errors in nats, lower is better.

## Reference results

| System | Error on ground-truth mels | Error on predicted mels | Output mel vs the predicted mel |
|---|---|---|---|
| base | 0.908 | 1.176 | 0.536 |
| tuned 100 steps | 0.937 | 1.156 | 0.650 |
| tuned 300 | 0.950 | 1.154 | 0.645 |
| tuned 900 | 1.003 | 1.148 | 0.660 |
| control 900 (ground-truth mels) | 0.846 | 1.197 | 0.444 |
| universal | 0.874 | 1.176 | 0.465 |

| Steps | Gain on predicted mels | Regression on ground-truth mels | Decision |
|---|---|---|---|
| 100 | +0.020 [+0.011, +0.029] | +0.029 [+0.018, +0.039] | inconclusive |
| 300 (chosen on validation) | +0.022 [+0.015, +0.030] | +0.042 [+0.025, +0.059] | inconclusive |
| 900 | +0.028 [+0.020, +0.037] | +0.094 [+0.059, +0.133] | reject |

**Hypothesis: not supported under the declared rule.** Tuning does help on predicted mels for unseen
speakers and texts: every gain interval is above zero. But the gain is small next to the gap it
should close (1.176 against 0.908), and it never clears the minimum gain while regression stays
inside the margin. Longer tuning buys little gain and much regression.

- The control matters. The same extra steps on ground-truth mels *raise* the error on predicted
  mels (1.176 to 1.197). So the gain comes from the predicted mels, not from extra training:
  +0.049 [+0.033, +0.066] over the control at 900 steps.
- The universal toy is better on ground-truth mels and no better than base on predicted mels.
- The output's mel moves *away* from the predicted mel (0.536 to 0.660) while the error against the
  recording falls. The paper reports the same direction for its mel error (Lesson 9.7, CLM-009).
  Here it says only that the tuned toy stops copying an over-smooth input.
- Reasonable decision: do not replace the checkpoint. If the product only ever sends predicted
  mels, regression on ground-truth mels may be the wrong gate. That argument is acceptable, but it
  must change the rule before the next run, not after this one.

## BREAK: tuned on mels with f_max 11,025 instead of 8,000 (900 steps)

| Question | Error difference |
|---|---|
| Absorbed: base minus tuned, on mismatched mels | +0.110 [+0.070, +0.168] |
| Left over: against a vocoder tuned and fed correctly | -0.003 [-0.007, +0.002] |
| Damage on correct ground-truth mels, against base | +0.144 [+0.124, +0.163] |
| Damage on correct predicted mels, against the correctly tuned one | +0.082 [+0.076, +0.087] |

On the mismatched mels the tuned toy is as good as the clean pipeline. A test that only looks there
says "fixed". The mismatch has moved into the weights: this checkpoint now has a *different,
undocumented contract*, and it fails on correct mels. The day somebody repairs the extractor,
quality drops. The contract diff of Lab B still reports the mismatch; a quality score does not.

Full absorption is possible here because the wrong extractor still covers all the frequencies that
the target needs. An extractor that throws information away, such as a lower f_max, need not be
absorbed; that case was not run.

## Expected answers

- Unit: the speaker. The three clips of one speaker are not independent.
- `check_pair` allows one hop because the two padding rules of Lesson 9.1 differ by one frame. A
  free-running mel has other durations and cannot be paired with the recording.
