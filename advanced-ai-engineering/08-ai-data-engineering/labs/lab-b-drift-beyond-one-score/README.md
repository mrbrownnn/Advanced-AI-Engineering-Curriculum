# LAB B — Drift Without a Single-Score Story

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 8.3).

## Situation

A dashboard shows PSI for one model input. When it turns red, someone is paged. The
team wants to know what red means: what changed, and did it hurt anyone? You will build
the score, build shift families whose causes are known, and test whether the score can
tell cause or harm.

## PREDICT gate

Fill `report.md` sections 1-2 and commit them before you run anything in
`experiments/`. Name the one score you would bet on, and the accuracy you expect it to reach on harm.

## What to build (`starter/`)

1. `shifts.py`: on small joint tables, the four factors P(X), P(Y), P(Y|X), P(X|Y); pure
   covariate, label and concept shift; and `name_shift`. The Lesson 8.3 table is the test.
2. `signals.py`: quantile bins, PSI with an explicit zero policy, error per slice, and
   `is_harmful`.
3. `alerts.py`: alerts with a cooldown, scored against incidents, and their cost.

`fixtures/world.py` is given: one feature, one deployed rule, eight shift families, and
year-long streams with planted episodes. Two families, `cov_stretch` and `mixed`, share
every x value, so P(X) is identical by design.

`run_shift_grid.py` measures harm for each family, asks each unlabeled score to predict
it, and measures how large PSI gets with no shift at all. `run_alert_stream.py` tunes
alert rules on the first half of each stream and scores them on the second half.

**Know what is given by construction.** `concept`, `rare_concept` and the reference have
the same P(X), so no X-only score can separate them. That is mathematics, not a finding.
The open questions are how well scores do on the shifts they can see, how much depends on
n and bins, and which alert rule is cheapest on held-out data.

## Covered here, and what is left to you

| §06 item | Where |
|---|---|
| Shift family, magnitude, binning, sample size, slice prevalence | `run_shift_grid.py` |
| Smoothing | tests; change `eps` in `run_shift_grid.py` for the grid |
| Alert precision, lead time, false alerts | `run_alert_stream.py` (`delay` = days from incident start to first alert) |
| High-signal/no-harm and low-signal/rare-harm cases | read them from the first table of `run_shift_grid.py` |
| High-dimensional inputs, embeddings, two-sample classifiers, many features tested at once | You |
| Reading the pinned TFDV source | You, from §05 Production Source Trace |

## BREAK

There is no planted bug file in this lab. Break the score itself:

1. From the first table, pick one cell with high PSI and no harm, and one cell with PSI
   near 0 and severe slice harm.
2. Take the `cov_stretch` and `mixed` pair at m = 1.0. For each, name the conditional that
   was held fixed, and show that the alarm is the same while the harm is not.
3. Choose a PSI threshold. Then find a sample size and bin count at which an unchanged
   world crosses it more than 5% of the time.

## Run

```bash
cd 08-ai-data-engineering/labs/lab-b-drift-beyond-one-score
python -m pytest tests -q          # your starter/
python experiments/run_shift_grid.py
python experiments/run_alert_stream.py
```

Each experiment prints a table and writes `results/<stamp>-<name>/raw.jsonl` and
`result.yaml`. Runs are never overwritten. Instructor: prefix with `LAB_IMPL=solution`.

## Submit

`report.md` (sections 1-2 committed before any experiment), your `starter/`, and the
`results/` directories you cite.
