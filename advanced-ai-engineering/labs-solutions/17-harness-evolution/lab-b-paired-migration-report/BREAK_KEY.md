# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_blocks.py` uses `itertools.groupby` on `user_id` without sorting the
rows first. `groupby` only joins neighbouring rows. The log is written one repeat at a
time, so each user becomes one "block" per repeat. Repeats are then counted as
independent users and the interval is too narrow. With one repeat it is correct, which
is why it looks fine at first. Fix: group by key regardless of order (the corrected
file reuses `block_effects`).

Observed, `generate(11, n_users=60, repeats=4)`:

| | n_blocks | mean | interval |
|---|---:|---:|---|
| bugged | 240 | 0.0135 | [-0.011, 0.038] |
| correct | 60 | 0.0135 | [-0.034, 0.061] |

## Expected answers

- Unpaired interval: ignores that both arms saw the same items, so it is wider.
- Row interval: counts correlated rows as independent, so it is too narrow.
- Lesson fixture: global undetermined, slice refuted, HOLD.

## Observed reference results (`run_migration.py`, 40 seeds, block = user)

Fraction of runs where some critical slice was refuted while global was not refuted:

| true refund effect | 300 users | 300 users, 5 repeats | 1200 users |
|---:|---:|---:|---:|
| 0 | 0.03 | 0.00 | 0.00 |
| -0.03 | 0.08 | 0.08 | 0.20 |
| -0.08 | 0.65 | 0.70 | 1.00 |
| -0.20 | 0.98 | 0.98 | 0.95 |

With 5 repeats the row interval missed the configured effect in 35-43% of runs; the
block interval in 2.5-5%. At zero effect only 6-8 of 40 runs reached RELEASE: the rest
were INCONCLUSIVE.

## Reading the hypothesis

It is not a general truth: it needs a large enough slice regression and enough blocks.
At -0.03 it fails in most runs. That is not proof of no regression. The effects are
inputs to the generator, so this measures the gate's behaviour, not any model. Miss
rates come from 40 runs, so their uncertainty is several points. Format-variant spread
(4.5 pp in the script) is also an input.
