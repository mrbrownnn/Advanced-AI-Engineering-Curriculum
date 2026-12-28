# LAB A — CHAIR from Scratch and the Say-Less Control

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 10.1).

## Situation

A colleague adds "describe the image briefly" to the caption prompt and reports that
hallucination dropped by more than half. You write the CHAIR metric yourself, check it on a
hand-labelled sample, and find out what the drop is made of.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Everything is in `starter/chair.py`:

1. the synonym table and the caption parser (whole words, singular, two-word names);
2. the ground-truth set from segments, reference captions, or both;
3. CHAIR with mentions per caption, per mention and once per object;
4. an audit of the flags per surface form;
5. the matched comparison: two caption sets cut to the same number of mentions per image.

Given: `singular()`, `fixtures/synonyms.txt` (20 categories, one line each) and
`fixtures/parse_gold.json` (12 captions with hand-written categories). `../_shared/toy_world.py`
draws scenes and annotations. `../_shared/toy_vlm.py` is a tiny vision-language model that
writes the captions. **All CHAIR values describe this toy, never a real captioner.**

The toy has something that real data does not have: the true scene. The experiment uses it once,
to show how many flags are missing annotations.

## BREAK

`run_say_less.py` contains the three breaks of the spec. Read the numbers and explain them:

1. ground truth from segments only;
2. one word moved to the wrong synonym line. Does the headline number tell you? Does the audit?
3. a caption set that names no vocabulary object.

## Coverage of the spec

| §06 item | Here | Left for the real thing |
|---|---|---|
| CHAIR in Python 3 | written and tested against a hand-labelled sample | run the pinned `chair.py` and your port on 50 captions; it needs Python 2 and its own singularizer |
| Decoding length, prompt, ground-truth source, unique or per mention | measured on the toy | a few hundred COCO val images and your VLM |
| Audit of flagged words | per surface form, with the true scene as a check | look at 10 flagged images by eye |
| 80 categories | 20 invented lines in the same format | the released `data/synonyms.txt` |

## Run

```bash
cd 10-multimodal-hallucination/labs/lab-a-chair-say-less
python -m pytest tests -q
python experiments/run_say_less.py    # writes results/<stamp>-say-less/
```

The experiment needs CPU `torch`; the tests do not.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
