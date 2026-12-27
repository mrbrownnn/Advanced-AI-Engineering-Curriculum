# LAB B — Attention Decoder Length Failures

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 8.2, Incident 08.1).

## Situation

An attention decoder decides its own length. The gate may fire early, late, or never, and a
step cap ends the loop if it does not. You will write that loop for a toy decoder and then the
monitor that a service needs: which runs were cut, which ran on, which skipped or repeated?

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/decoder.py`: the attention softmax, the gate rule, and the decoding loop with its two exits.
2. `starter/monitor.py`: cap arithmetic, the order of attended positions, diagonality, a label for
   each run, and a cheap alarm that sees only frame counts.

Provided, read it: `starter/toy.py`. It has synthetic symbol strings with natural durations, the
encoder, the location score, and the gate. **It is a hand-set toy, not Tacotron 2.** There is no
audio. "Symbol error rate" compares the attended symbols with the text and stands in for round-trip
word error rate.

The toy keeps three mechanisms: attention sees content and past attention, dropout stays on, and
only the gate or the cap ends the loop. Two things follow from arithmetic, not from the simulation:
speech longer than 11.61 s must hit the cap, and the weights were chosen so that 3 s plain sentences
work. The open question is what happens between those two.

## BREAK

1. Sentences of 14 s and 20 s. Raise the cap to 2000. Which failures disappear, and which stay?
2. Repetitive text ("very very very"). Compare the label with the length alarm.
3. Thresholds 0.9, 0.95, and 0.99. When does a good short sentence become babble?
4. `content_weight=2`. Short sentences still work. What happens at 14 s?

## Coverage of the spec

| §06 item | Here | Left for a pinned Tacotron 2 checkpoint |
|---|---|---|
| Sentence length, repetition | experiment, 2-20 s | real sentences of the same lengths |
| Cap and gate threshold | experiment | the same two settings in `hparams.py` |
| Punctuation | not modelled | with and without final punctuation |
| Frames, cap hits, frames per symbol, diagonality | experiment | the same monitor code on exported alignments |
| Round-trip WER | symbol error rate from attention | ASR on the audio |
| Duration-based comparison | stated: length is a sum, coverage is by construction | same sentences through FastSpeech 2 or VITS |

## Run

```bash
cd 08-acoustic-model-tts/labs/lab-b-attention-length
python -m pytest tests -q
python experiments/run_lengths.py     # writes results/<stamp>-lengths/
```

## Submit

`report.md`, your two modules, and the `results/` directory you cite.
