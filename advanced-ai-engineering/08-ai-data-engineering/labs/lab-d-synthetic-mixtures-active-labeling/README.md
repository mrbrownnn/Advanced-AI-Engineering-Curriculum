# LAB D — Synthetic Mixtures and Active Labeling

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 8.5 and 8.6).

## Situation

There is money for more training data. One group wants to generate it. Another wants to
let the model choose what humans label. Both show a plot where their method wins on
average. You will compare the options at equal training tokens and equal annotation
minutes, and look at the slice the average hides.

## PREDICT gate

Fill `report.md` sections 1-2 and commit them before you run anything in
`experiments/`. Predict the sign of the mean change and of the rare-slice change for a 60% synthetic share, once with 40 and once with 400 unique real records.

## What to build (`starter/`)

1. `mixtures.py`: synthetic share by examples and by tokens, `compose` (a mixture at a
   fixed token budget), `ancestry_errors`, and `novelty`.
2. `acquisition.py`: uncertainty and diversity-aware ordering, a budget in minutes,
   adjudication with abstentions, rater disagreement, and the cost table of Lesson 8.6.

`fixtures/world.py` is given. It is a 2-D toy world, not a language task. The common 95%
follows one rule and the rare 5% follows the opposite rule. The generator fits one
Gaussian per class. The `independent` judge audits against the true rule. The
`correlated` judge is the generator's own class model. In round 3 the generator has been
refitted twice on its own accepted output.

`run_mixtures.py` compares shares, judges and rounds with paired seeds.
`run_acquisition.py` compares random, uncertain and diverse batches on four workloads.
Neither script assumes an answer. "No clear difference" is a valid result.

## Covered here, and what is left to you

| §06 item | Where |
|---|---|
| Real/synthetic ratio, recursion round, judge | `run_mixtures.py` |
| Correlated judge error, rare modes, ancestry, novelty | `run_mixtures.py`, tests |
| Query policy, annotation budget, cost-normalized curve | `run_acquisition.py` (at 200 minutes and at 120 money units; the full curve is in `raw.jsonl`) |
| Early miscalibration, redundant uncertain cases | workloads `bad start` and `junk in the pool` |
| Temporal shift | workload `holdout shifted to rare` (the target has more rare cases than the pool) |
| Disagreement and adjudication | `adjudicate`, `rater_disagreement`, the `escal.` column |
| Real text, a real generator model, human raters, a label guide, blind assignment | You |

## BREAK

There is no planted bug file in this lab. Attack the conclusion instead:

1. Compare the `rejected` and `labels ok` columns of the two judges. When does a low
   rejection rate mean good data, and when does it mean agreement with itself?
2. Look for a setting where the mean gain is clearly above zero and the rare-slice change
   is clearly below zero. Pass other real-data sizes on the command line, for example
   `python experiments/run_mixtures.py 20 60 100 200`. Count how many cells you looked
   at before you found one, and repeat that cell with more seeds.
3. Compare `queue acc` with the holdout accuracy. What would you have concluded from the
   queue alone?

## Run

```bash
cd 08-ai-data-engineering/labs/lab-d-synthetic-mixtures-active-labeling
python -m pytest tests -q          # your starter/
python experiments/run_mixtures.py        # optional: [seeds] [unique real records ...]
python experiments/run_acquisition.py     # about 10 s
```

Each experiment prints a table and writes `results/<stamp>-<name>/raw.jsonl` and
`result.yaml`. Runs are never overwritten. Instructor: prefix with `LAB_IMPL=solution`.

## Submit

`report.md` (sections 1-2 committed before any experiment), your `starter/`, and the
`results/` directories you cite.
