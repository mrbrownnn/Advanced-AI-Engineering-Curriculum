# LAB C — Labels, Baselines and the Language Prior

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 10.4 and 10.5).

## Situation

A table says that model A beats model B by one point on POPE, and that both "see well" because
they are far above 50%. You check three things that the table does not show: which file was
scored, how good the labels are, and how much of the score is left without the image.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Everything is in `starter/priors.py`:

1. a fingerprint of a split file that ignores row order but notices every changed label;
2. constant baselines, corrected label sets, and the recall ceiling that label errors impose;
3. the image gain, the retained share, and the retained share above the constant baseline;
4. the override rate, and the agreement of FP and FN with the blind answer next to its base rate.

Both experiments import `counts`, `metrics` and `lmms` from your **LAB B**. Finish that lab first.

`run_labels.py` plays the re-annotation story with toy scenes. The "original" file comes from
annotations with errors. **The error rates are inputs, set near the ones that Lesson 10.4
quotes**, so the lab shows consequences of such rates and does not confirm them.
`run_prior.py` asks the toy model the same questions with full, degraded and missing images.
Its colour questions are the conflict probe: in the conflict slice no object has its usual colour.

## BREAK

1. Score against the "short copy": the same benchmark name with 98 "no" rows missing.
2. Four kinds of "no image": a zero, a white and a black image, and no image tokens at all.
   Caption each of them. Which one is a blind control, and which are images?

## Coverage of the spec

| §06 item | Here | Left for the real thing |
|---|---|---|
| Label sets | simulated original and corrected labels | POPE and RePOPE files; hash them with your `fingerprint` |
| OPERA's 2910-row file | a synthetic short copy | the file itself, against the official 3000 rows |
| Rank changes | two checkpoints, one at three answer thresholds | at least two real models |
| Blank, 75% of tokens dropped, noised | measured on the toy | the same conditions on your VLM; its image tokens may be far more redundant |
| Conflict images | recoloured objects | 50 edited and 50 normal images |

## Run

```bash
cd 10-multimodal-hallucination/labs/lab-c-labels-baselines-prior
python -m pytest tests -q
python experiments/run_labels.py    # writes results/<stamp>-labels/
python experiments/run_prior.py     # writes results/<stamp>-prior/
```

The experiments need CPU `torch`; the tests do not.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
