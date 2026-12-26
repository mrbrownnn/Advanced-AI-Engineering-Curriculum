# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted-code bug in this lab; the BREAK
items are injected faults. All numbers come from the synthetic replay server.

## Expected answers

- Alias move: `alias` violation. Deprecated parameter on the new target:
  `param:temperature`. Setting the default value is accepted.
- Missing ablation: `unknown`, `causes == []`.
- Unlogged drift: the digest of the old manifest is unchanged, the replay of the old
  manifest no longer matches history, verdict `unknown`.
- Interaction fixture: total -26 pp, interaction -24 pp, verdict `interaction`.

## Observed reference results (`run_attribution.py`, 40 seeds per cell, tol 0.02)

One seeded field changed together with one harmless field. Fraction of runs that named
the seeded field (field = model; other fields behave alike by construction):

| true drop | items | replay noise | localized |
|---:|---:|---:|---:|
| 0.01 | 200 / 2000 | 0 | 0.00 |
| 0.03 | 200 / 2000 | 0 | 1.00 |
| 0.03 | 200 | 0.02 | 0.20 |
| 0.03 | 2000 | 0.02 | 0.97 |
| 0.10 | 200 | 0.02 | 0.60 (13 of 40 runs said `interaction`) |
| 0.10 | 2000 | 0.02 | 1.00 |

## Reading the hypothesis

It holds only in stable replay with effects larger than `tol`. It fails with small
effects and with noisy replay on few items: the contrast then finds nothing, or invents
an interaction. Noiseless results follow from the server's construction and are not
evidence about real systems. Drops below `tol` are invisible by definition of `tol`.
The rule here is a point threshold; a good report proposes an interval-based rule.
