# LAB B — Subsampling, Frame Rate, and Feasibility

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 5.3).

## Situation

A team wants to move an encoder from 4x to 8x subsampling to save compute. You must say
what it saves, which utterances it makes impossible to train on, and what it does to WER.
The answer depends on the tokenizer, on the speaking rate, and on one more thing that you
will find in the WER experiment.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/frames.py`: frame durations and counts, the feasibility test, speed perturbation,
the attention tensor size, the time drift from a wrong hop, and a paired interval for a WER
difference.

Provided in `../_shared/`, read them: `toy_speech.py` (features, letter times, tokenizers),
`ctc_model.py` (a tiny encoder and its training loop), `peakmem.py` (peak live tensor bytes).

**There is no audio and no real language.** Features are fixed random vectors per letter,
blended and noisy. Words are invented. Memory and times are really measured on your CPU,
for a one-block encoder. WER describes the toy.

## BREAK

1. Speed-perturb the audio to 1.3x. Which cells become infeasible, and at which speaking rates?
2. Change the hop to 12.5 ms and leave the time conversion at 10 ms. How does the error
   grow through a file? How would you tell it from a constant offset?
3. Training runs with `zero_infinity=True`. Find the cell where about half of the training
   set contributes nothing. Does anything in the loss tell you?

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| T, attention bytes | exact, checked against the model | your encoder's layer count and attention type |
| Peak memory, encoder time | measured on CPU, one block | a small Conformer on your GPU |
| Infeasible count by tokenizer, speed, rate | 2000 synthetic utterances, a 1024-piece BPE | your training manifest and tokenizer |
| Greedy WER with uncertainty | tiny models, a 64-piece BPE | real data, several training seeds |

The WER part uses 64 pieces because 30 words cannot fill 1024. Do not mix the two tokenizers in your report.

## Run

```bash
cd 05-ctc-transducer-asr/labs/lab-b-subsampling-feasibility
python -m pytest tests -q
python experiments/run_cost_feasibility.py   # writes results/<stamp>-cost-feasibility/
python experiments/run_wer.py                # writes results/<stamp>-wer/, about 20 s
python experiments/run_wer.py --steps 600    # the same with a larger budget, one to two minutes
```

Write your conclusion about 8x after the first WER run. Then run the larger budget and see if it survives.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
