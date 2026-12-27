# LAB D — Hallucination Suppression vs Deletion

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 6.7).

## Situation

Your captions write "thank you" on hold music. Four people propose four fixes: a VAD, a
silence threshold, a phrase blocklist, and "just raise the no-speech score". Each shows a
chart where phantom text falls. Nobody shows what else disappears. You will build the
score that shows both, and test the claim that nothing comes for free.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/rates.py`: HR and DR with counts, a Wilson interval, a clip-by-clip trade
   against the baseline, and the cost at which two methods are equal.
2. `starter/mitigations.py`: an energy VAD (input), an isolated-emission rule (decoding), and
   a phrase bag built on separate clips (output).

Provided, read it: `toy_recognizer.py`. It makes real waveforms: silence, room tone, music,
noise, and vowel "speech" from parameter sets. A small trained recognizer spots phrases in
log-mel features. It is **not Whisper**. It writes a phrase when acoustic evidence plus a
language prior beats a null score. The invented text is measured, not drawn at random. The
priors and the null score are invented numbers, so the size of HR is a property of this toy.

The fourth fix is already in the recognizer: `asr(audio, null_score=...)`. It stands in for
the null-token abstention idea in Lesson 6.7, not for that paper's method.

## BREAK

The experiment ends by scoring DR again on test sets with a hole:

1. no references that say "thank you" or "bye";
2. no quiet clips at -30 dBFS.

For each hole, find the method that suddenly looks free. Then plan one more hole that would
flatter your own favourite, and test it.

## Coverage of the spec

| §06 item | Here | Left for a real checkpoint |
|---|---|---|
| Non-speech set of four types, short-utterance set | synthetic audio | at least 50 and 100 real clips (Lesson 6.7) |
| Baseline, VAD, phrase filter | toy | your VAD, your most frequent phrases |
| `hallucination_silence_threshold` | a toy rule with the same idea | the option itself, `timing.py` at the pinned commit |
| Frontier method | null-score shift on the toy | one published method, if code is available |
| WER on speech-only audio | long toy utterances | a standard test set |

## Run

```bash
cd 06-encoder-decoder-asr/labs/lab-d-suppression-deletion
python -m pytest tests -q
python experiments/run_tradeoff.py     # writes results/<stamp>-tradeoff/, about 10 s
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
