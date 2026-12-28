# LAB D — Visual Contrastive Decoding Against Matched Controls

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 10.6 and 10.7).

## Situation

A pull request adds visual contrastive decoding (VCD). Its author shows two results: accuracy on
POPE went up against sampling, and captions contain fewer invented objects. You write the
contrast from the equations, build the controls that the pull request lacks, and check that the
decoding loop does what it says.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Everything is in `starter/contrast.py`:

1. the noise schedule and the distorted image;
2. the plausibility constraint, alone and with the contrast;
3. three controls: constraint only, the yes-push rule, and a logit bias matched to a yes-ratio;
4. the flip table and the a/k identity.

Provided: `starter/bugged_vcd.py`, the decoding loop with two branches and their caches. It calls
your `contrast()`. `../_shared/toy_vlm.py` is the model. The POPE experiment imports
`scoring.py` from your **LAB B**, the caption experiment imports `chair.py` from your **LAB A**.

**The model is a toy with 32 image tokens.** The size and even the direction of an effect here
say nothing about VCD on LLaVA. The controls and the instruments transfer; the numbers do not.

## BREAK

1. **Planted bug.** `starter/bugged_vcd.py` runs, and its captions read well. Something in it is wrong.
   Find it by measuring, with `run_captions.py`: compare its rows with each other and read the step table.
   Fix it in place. `tests/test_break.py` stays red until you do. Those tests need none of your code.
   Keep the results from before and after.
2. Run with the code fallback alpha = 0.5 (in `run_pope_controls.py`).
3. Read the yes-push rule on the split where the model already leans to yes.

## Coverage of the spec

| §06 item | Here | Left for the real thing |
|---|---|---|
| VCD from the equations | written, tested on the lesson's numbers | compare your `contrast` with `vcd_sample.py` at the pinned commit, on saved logits |
| alpha, noise step, sampling or greedy, seed, split | grid on the toy; beta is fixed at 0.1 | the same grid on your VLM; add beta 0.2, the value of the shell script |
| Matched control, constraint only | with intervals over images | the POPE COCO files |
| Time and prefill count | measured, CPU | GPU time per item, where the vision encoder dominates |
| CHAIR on 100 captions | 300 toy captions, true scenes as ground truth | 100 COCO captions, union ground truth |

## Run

```bash
cd 10-multimodal-hallucination/labs/lab-d-vcd-matched-controls
python -m pytest tests -q
python experiments/run_pope_controls.py    # writes results/<stamp>-pope-controls/
python experiments/run_captions.py         # writes results/<stamp>-captions/
```

Tests and experiments need CPU `torch`.

## Submit

`report.md`, your `starter/` with the repaired loop, and the `results/` directories you cite.
