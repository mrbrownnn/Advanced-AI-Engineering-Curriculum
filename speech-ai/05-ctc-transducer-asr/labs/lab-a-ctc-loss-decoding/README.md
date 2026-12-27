# LAB A — CTC Loss, Feasibility, and n-gram Decoding

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 5.1 and 5.2).

## Situation

You own the loss and the decoder of a CTC recognizer. First you prove that you understand
the loss: your own recursion must agree with the library, also on inputs that have no
answer. Then you use that recursion to audit a beam search that somebody else wrote, and
you tune its language-model weights on dev data.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/ctc.py`: the collapse map, the extended sequence, the shortest feasible
   length, and the forward recursion in log space.
2. `starter/decode.py`: best-path decoding, the fused score, the tie point of the word
   bonus, and the rule that picks weights from a dev grid.

Provided, read them: `../_shared/ctc_toy.py` makes sentences from a bigram chain, a word
LM, and posteriors. `../_shared/metrics.py` counts errors. `starter/bugged_beam.py` is the
prefix beam search.

**The posteriors are drawn at random around a known path. No network is trained and there
is no audio.** The WER values describe this generator, not a recognizer.

## BREAK

1. Planted bug: `starter/bugged_beam.py` runs, ranks hypotheses and gains from the LM. It
   still computes something wrong. Finish `ctc.py` first, because your likelihood is the
   instrument. Find the bug by measuring, not by reading alone. Fix it in place.
   `tests/test_break.py` stays red until you do.
2. Put the blank index in a target (`run_loss_check.py`). What does the library say?
3. Decode with the blank read as the last class, with a word bonus of 3, and with an LM
   that was trained on capitalized text (`run_decoder_grid.py`). Name the error type that
   grows in each case.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Recursion against `ctc_loss`, infeasible set | exact, 400 random cases | the same count on your training manifest |
| Target length, repeats, T | experiment | real tokenizers |
| LM weight, word bonus, beam width | grid on synthetic dev data | a KenLM model and real dev audio |
| WER split, decode time | measured (pure Python decoder) | a production decoder |
| Blank and normalization breaks | experiment | your checkpoint's manifest |

## Run

```bash
cd 05-ctc-transducer-asr/labs/lab-a-ctc-loss-decoding
python -m pytest tests -q
python experiments/run_loss_check.py      # writes results/<stamp>-loss-check/
python experiments/run_decoder_grid.py    # writes results/<stamp>-decoder-grid/
```

Run the grid once before and once after you repair the beam search. Keep both directories.

## Submit

`report.md`, your `starter/` with the repaired beam search, and the `results/` directories you cite.
