# LAB E — Total-Length Rule Under Short and Mixed-Script Text

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 8.7, Incident 08.1). The spec asks
for a GPU and an F5-TTS checkpoint. The length decision happens before the first network call, so this
package studies it alone, on a CPU. What the network does with a wrong length is left for the real model.

## Situation

Two tickets came in after a release. "Yes." sounds drawn out, and Chinese answers under the English brand
voice sound rushed. The dashboard is green. You will rebuild the length rule from Lesson 8.7, replay
requests through it by slice, and test two repairs: removing the short-text slowdown, and a rule that
counts syllables.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/length_rule.py`: the byte-ratio rule with a full trace, its floor and its two replay switches, a
syllable counter for both scripts, the syllable-based rule, and the slice names.

Provided, read it: `starter/speech_world.py` has texts with known syllable counts and a model of natural
length. **The seconds per syllable are assumptions, not measurements.** The bytes and frames are exact.
The size and even the direction of the cross-script error depend on the assumed rates, so the experiment
sweeps one of them. The fix uses its own constants (`NOMINAL` in the experiment). They match the assumed
world in the main table and not in the sweep.

A length that is too long can come out as silence or as slow speech. Without a network we cannot know
which. The experiment prints both extremes: the extra seconds if speech stays at the normal rate, and the
syllables per second if it is stretched to fill the time.

## BREAK

1. "Yes.", "OK", and a three-character Chinese reply under an English prompt. Trace each one by hand.
2. Remove the short-text slowdown. Are short replies right now?
3. A wrong prompt transcript: half of it missing, or a sentence too many. Which rule survives?
4. Give the syllable rule a wrong Chinese rate. When is it worse than the byte rule?

## Coverage of the spec

| §06 item | Here | Left for a pinned F5-TTS checkpoint |
|---|---|---|
| Byte length, prompt and target language | experiment by slice | the same requests, synthesized |
| `speed`, `fix_duration` | in the rule and its tests | check the meaning of `fix_duration` at your pin |
| Alternative length rule | syllable rule | pass its result as the fixed length |
| Requested frames | exact | log them per request |
| Trailing silence, syllables per second | the two extremes, computed | measured on the audio |
| Round-trip WER, prompt leakage | not covered | ASR on the output, overlap with the prompt text |

## Run

```bash
cd 08-acoustic-model-tts/labs/lab-e-total-length-rule
python -m pytest tests -q
python experiments/run_replay.py     # writes results/<stamp>-replay/
```

## Submit

`report.md`, `starter/length_rule.py`, and the `results/` directory you cite.
