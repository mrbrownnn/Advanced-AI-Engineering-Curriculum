# LAB C — Instructor / BREAK Key

Open only after submitting. No `bugged_*.py` here; the faults are in
`fixtures/toolloop.py` (the module's planted bug is in Lab D).

## Seeded faults

- H1 and H2 both mint a new idempotency key per retry (common mode).
- H2 reads the oldest policy instead of the effective one.
- m2 escalates at `amount >= limit` instead of `>`.
- b2 does not deduplicate.

## Observed reference run (synthetic, 224 scenarios, 8 targets)

| | faithful | shared mock |
|---|---|---|
| scenarios with a disagreement | 32 | 32 |
| scenarios with a violating target | 52 | 28 |
| common-mode misses (all agree, all wrong) | 24 | 0 |

The mock hides `C-ONE` (42 scenarios) and `C-JOURNAL` (14). On the mock, every
remaining violation shows up as a disagreement, which looks reassuring and is
wrong.

A second trap: at `amount=2000` only `h1-m2-*` violate. H2's stale limit (5000)
hides m2's comparison fault.

Mutation with the reference registry (11 mutants, 2 equivalent on the grid):
baseline score 5/9 = 0.56; after promoting three scenarios 7/9 = 0.78.
F-16 table: 0.40 before T3, 0.80 after, M6 survives, as in Lesson 16.4.

## Survivors after promotion (ranked)

1. `no_stop_on_success`: high. On b1 the reused key absorbs the repeat, so the
   suite (b1 only) sees nothing. On b2 it pays three times. Kill it by running
   the suite on b2 or by asserting on ledger calls.
2. `timeout_too_long`: low. It changes events but breaks no contract clause; a
   latency requirement would be needed. A learner may adjudicate it equivalent
   **for this contract** if they say so; the score then reads 7/8.

`auth_removed` is killed by one scenario only (`viewer`). One deleted test would
leave an authorization gap with a high score.

## Did the hypothesis hold?

Partly, and mostly by construction. The largest common-mode defect (retry key)
is exposed by the receiver-side oracle on a faithful dependency, not by mutation.
Mutation did show gaps that the eight targets can never show, because no target
varies the schema check or the stop rule. Method overlap: every non-equivalent
mutant changes behaviour against the correct harness, so a differential run that
*included* the correct harness would have flagged all of them. The suite after
promotion still misses two.

## Expected answers

- Status-only oracle: `C-ONE`, `C-LIMIT`, `C-JOURNAL` and `C-AMOUNT` disappear,
  so `new_key_on_retry`, `journal_after_call` and `amount_unchecked` survive.
