# LAB B — One Output Set, Many POPE Numbers

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 10.2 and 10.3).

## Situation

Two teams evaluated the same model on "the same benchmark". One reports recall 0.96, the other
0.43. Both kept their raw outputs, and the outputs are identical. You write the parsers and the
count rules that sit between the text and the number, and measure how far each one moves it.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Everything is in `starter/scoring.py`:

1. four parsers: official POPE, VCD, a stated-answer extractor in the style of lmms-eval, RePOPE;
2. counts that keep unread answers in cells of their own;
3. the five metrics under four count rules: lmms-eval at `b328f2b`, at `f95f681`, before PR #1592, and RePOPE's drop rule;
4. the standard error of Lesson 10.2, once from the design-effect formula and once from the data.

`../_shared/toy_vlm.py` writes the answers. With the one-word suffix it says "Yes." or "No.".
Without it, it answers in one of five styles, depending on the object, because its training
text did. The styles are chosen to hit different parser rules. **So the size of the spread
follows from the style mix of this toy.** What each parser does to a given string is exact.

## BREAK

The prompt without the suffix is the break of the spec. For each parser, name the answer style
that hurts it most, and the direction in which the error moves recall and the yes-ratio.

## Coverage of the spec

| §06 item | Here | Left for the real thing |
|---|---|---|
| Parsers | written from Lesson 10.3; the five strings of its table are tests | run the pinned scripts on the same outputs |
| lmms-eval extractor | a simplified version with four patterns | `yes_no_extract.py` at `b328f2b` has more cases; use it |
| Harness versions | the two count rules that changed, with one extractor for all versions | install lmms-eval at both commits and re-score; also check how each version computes F1 |
| Three splits, two prompts | 500 synthetic scenes, 3000 questions per split | the POPE COCO files and your VLM |

## Run

```bash
cd 10-multimodal-hallucination/labs/lab-b-one-output-many-numbers
python -m pytest tests -q
python experiments/run_rescore.py    # writes results/<stamp>-rescore/ (raw outputs, about 2 MB)
```

The experiment needs CPU `torch`; the tests do not. Labs C, D and E import `counts` and
`metrics` from this lab, so finish it first.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
