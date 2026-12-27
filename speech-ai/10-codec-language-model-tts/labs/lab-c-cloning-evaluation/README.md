# LAB C — Zero-Shot Cloning Evaluation Under Prompt Control

**Hardware**: CPU (the real checkpoints need a GPU or Colab; not packaged)
**Effort**: 4.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 10.2).

## Situation

Three systems claim to follow a voice from a short prompt. The vendor reports one
similarity number. You will build the evaluation that such a number needs: a ground-truth
row, a stated protocol, paired intervals over speakers, and SIM per segment. Then you will
use it to test how prompt length, prompt condition and prompt transcript matter.

This lab is about **evaluation**. There is no audio and no real voice. A "speaker" is a set
of random parameters and an utterance is an array of made-up feature values.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/evaluate.py`: cosine similarity, SIM per segment, edit distance and corpus WER,
normalisation against ground truth, a protocol check that names what differs, and a paired
bootstrap over speakers.

Provided, read it: `starter/toy_world.py`. It has the synthetic speakers, three channels, a
toy prompt-conditioned system in three settings, two speaker-verification (SV) models and a
toy recogniser. The toy system estimates a voice from the prompt and shrinks the estimate
towards an average voice. With a transcript it also estimates how the speaker says each
word. **The size of every effect follows from this design.** The directions are not written
in, but they are properties of this toy, not of a real TTS model.

## BREAK

1. Swap the SV model (SV-1 against SV-2). Report how far raw SIM moves and in which cells
   the order of the systems changes.
2. Compare "SIM to prompt" with "SIM to enrolment" for the noisy prompt. One goes up and
   one goes down. Which one would you put in a release gate?
3. Look at "eager, fading" on the 60 s paragraph, whole file against pieces.

There is no planted bug in this lab.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Prompt length 3/6/10/15 s | toy system | consenting speakers or a licensed corpus, and one open checkpoint |
| Clean, noisy, reverberant prompts | simulated on features | real noise and room responses at known levels |
| Correct, wrong, absent transcript | toy system | "absent" only where the model supports it |
| SIM per utterance and per 10 s piece | experiment | a fixed SV checkpoint, named in the protocol |
| Round-trip WER | toy recogniser | a fixed ASR checkpoint and normaliser |
| Paired intervals over speakers | your code | the same code |
| Swap the SV model | two toy SV models | two real SV checkpoints |

## Run

```bash
cd 10-codec-language-model-tts/labs/lab-c-cloning-evaluation
python -m pytest tests -q
python experiments/run_prompt_grid.py     # writes results/<stamp>-prompt-grid/ (about 1 MB)
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite. For real recordings,
include the consent basis for each speaker (LAB D).
