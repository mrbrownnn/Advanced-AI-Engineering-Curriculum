# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference run (toy codecs, K = 64, 4 levels; phone chance 0.125, speaker chance 0.0625)

| Codec | Phone accuracy, levels 1-4 | Speaker accuracy, levels 1-4 |
|---|---|---|
| acoustic | .800 .341 .228 .225 | .656 .906 .969 .969 |
| distilled | .875 .194 .228 .228 | .625 1.00 .906 .938 |
| split | .875 .800 .341 .228 | .625 .656 .906 .969 |

Shuffled codes: 0.113 to 0.132. The phones are not equally frequent, and the probe is noisy.

| Codec | Phone error, 1 / 2 / 4 levels | Speaker cosine, 1 / 2 / 4 | RMSE dB, 1 / 2 / 4 |
|---|---|---|---|
| acoustic | .217 / .133 / .135 | .829 / .940 / .977 | 3.42 / 2.58 / 1.88 |
| distilled | .153 / .151 / .147 | .433 / .965 / .985 | 4.18 / 2.48 / 1.80 |
| split | .153 / .147 / .131 | .433 / .840 / .967 | 4.18 / 3.10 / 2.04 |

The recogniser makes 0.149 errors on original mel frames, so differences near that value mean little.

Each codec is fitted once. Rounding differences in the k-means input moved the distilled codec's
levels 3 and 4 by up to 0.06, so read those cells to one decimal. Speaker accuracy has only
32 test utterances, about 0.03 per utterance.

## Hypothesis

**Level 1 of the distilled codec is more phonetic than its later levels: held** (+0.68
against level 2, by-speaker interval [0.64, 0.72]). **But it does not show what the colleague
claims.** The acoustic codec, with no distillation, has the same pattern: +0.46 [0.38, 0.58].
A likely reason: phones change the spectrum most here, so any first level picks them up. The
effect of distillation is level 1 against level 1: +0.075 [0.033, 0.126].

Real speech has more sources of variance (channel, prosody, noise). The first level of a real
acoustic codec may be much less phonetic. Only the real probe can tell.

## Expected answers

- **Speaker in the semantic level.** 0.625 is ten times chance. "Speaker-poor" is not
  "speaker-free". One-hot counts over an utterance add up small per-frame cues.
- **Speaker is spread over the later levels** in the residual stack. Levels 2-4 of `distilled`
  carry it almost completely.
- **Split against single stack.** Moshi reports better listening quality for the split. Here
  the split has the higher RMSE (2.04 against 1.80), since its acoustic levels repeat what
  level 1 already coded: its level 2 probe equals the acoustic codec's level 1. This does
  not contradict Moshi. Their argument is about an encoder and quantizers that are trained
  together, where distillation and quality compete. Our latent is fixed, so nothing competes.
- **Intervals.** By frame, [0.064, 0.084] for the distillation effect. By speaker, [0.033,
  0.126], about four times wider. Frames of one speaker are not independent. Four held-out
  speakers are few, so even the wider interval is rough.
- **Random frames in the test set** raise accuracy only from 0.859 to 0.870 here, because a linear
  probe on 256 columns cannot memorise much. A probe with more capacity would gain more.
- **What the teacher decides.** It removes the utterance mean by construction, so "level 1
  carries less speaker" is partly built in. That it became more phonetic is not: the
  teacher never sees a phone label.
