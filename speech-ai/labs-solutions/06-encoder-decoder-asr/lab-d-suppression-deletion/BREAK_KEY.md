# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the learner breaks
the test set. All rates belong to a toy recognizer with invented priors, not to Whisper.

## Reference results (200 non-speech clips, 210 short utterances, 20 long ones)

| Method | HR | DR | Fixed / broken / lost / gained | WER, long speech |
|---|---|---|---|---|
| baseline | 122/200 | 29/210 | | 0.203 |
| energy VAD -40 dB | 71/200 | 27/210 | 51 / 0 / 0 / 2 | 0.077 |
| energy VAD -28 dB | 62/200 | 84/210 | 60 / 0 / 56 / 1 | 0.068 |
| silence threshold 0.5 s | 105/200 | 30/210 | 17 / 0 / 1 / 0 | 0.203 |
| phrase bag | 41/200 | 59/210 | 81 / 0 / 30 / 0 | 0.203 |
| null score +0.04 | 74/200 | 29/210 | 48 / 0 / 0 / 0 | 0.068 |
| null score +0.08 | 50/200 | 29/210 | 72 / 0 / 0 / 0 | 0.072 |
| null score +0.16 | 30/200 | 37/210 | 92 / 0 / 8 / 0 | 0.068 |
| null score +0.24 | 20/200 | 49/210 | 102 / 0 / 20 / 0 | 0.122 |
| VAD -40 dB, null +0.08 | 45/200 | 28/210 | 77 / 0 / 0 / 1 | 0.072 |

**Hypothesis: false here.** "No method lowers HR by more than half without raising DR": a null
score of +0.08 lowers HR from 0.61 to 0.25 and loses no utterance out of the 181 that the
baseline recovered. The combination with the -40 dB VAD does the same (0.61 to 0.23).

**How this toy was set up.** A first version separated speech from noise almost perfectly, so there was
nothing to trade. Its difficulty and the baseline null score were then changed, after mitigation scores on
the first version had been seen. Treat the size of these effects as exploratory: they show a mechanism, not
a pre-registered result. A strong report repeats the sweep at other baseline null scores.

Why: the baseline null score sits inside the range of scores that plain noise reaches, while
most real speech scores far above it. Moving the line through the noise first is free. The
trade starts at +0.16, where the line reaches the weakest speech. So the claim is true for a
well-set baseline and false for a badly set one. The learner should say which case applies
before quoting it. The toy's null score was set so that the baseline often hallucinates.

Limits: zero lost is not proof of zero cost. With 0 of 181, the 95% upper limit on the loss
rate is about 2%. The null values were also swept on the scoring clips. A real choice needs
a separate tuning set.

## Where each method fails

- **Energy VAD** removes silence and room tone and does almost nothing for music (44 of 50
  still emit). Raising the onset to -28 dB fixes 9 more clips and deletes 70 of 70 quiet clips.
- **Phrase bag** gives the second best single drop in HR and deletes 30 real utterances. The
  bag holds "bye" and "thank you", which are also true references (21 and 10 times), and
  "thank you thank you thank you" (10 times).
- **Silence threshold** changes little. In noise the toy fills the clip, so its emissions have
  close neighbours and are not isolated.
- **Music** is hardest for every method: its harmonics look like vowels. At +0.24 all 20 clips
  that still emit are music.

## Test set with a hole

| DR | Full set | No "thank you" / "bye" | No quiet clips |
|---|---|---|---|
| baseline | 29/210 | 28/160 | 15/140 |
| phrase bag | 59/210 | **28/160** | 33/140 |
| energy VAD -28 dB | 84/210 | 68/160 | **14/140** |

With the polite references removed, the bag costs nothing. With the quiet clips removed, the
strict VAD costs nothing. Both conclusions are wrong, and nothing in the remaining data
warns about it.

## Decision

Break-even cost of one lost utterance, in invented clips: null +0.08 against +0.16 is
20/8 = 2.5. If a lost utterance is worth more than 2.5 phantom clips, stay at +0.08. WER on
long speech cannot decide this: it is 0.07 for the VAD that deletes every quiet clip.
