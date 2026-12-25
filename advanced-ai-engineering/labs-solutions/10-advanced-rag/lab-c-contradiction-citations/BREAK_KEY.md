# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. Numbers are from the reference run of the shipped seeds. Absolute
rates depend on the assumed scenario and defect mix. This lab has no planted bug; the module's planted bug is in Lab A.

## Lesson 10.4 table

| Query date | rule 4 as written | strict variant |
|---|---|---|
| 2026-03-15 | 90 EUR (S3) | **unresolved: 100 and 90 EUR** |
| 2026-04-15 | 90 EUR (S3) | unresolved: 120 and 90 EUR |

The strict result on 2026-03-15 is not shown in the README. S1 (global) is valid from 2026-01-01, later than S3
(2025-12-01), and no record says that S3 is still in force. The strict wording therefore applies to S1 as well. README §09 lists
90 EUR for this date without naming a variant. Accept "unresolved" from a learner who declared the strict variant. No test
fixes this cell.

## Conflict policies (2,000 histories)

| Record rate | newest wrong | majority wrong | rules wrong | strict wrong | strict needless abstention |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.773 | 0.758 | 0.163 | 0.076 | 0.169 |
| 0.5 | 0.773 | 0.758 | 0.121 | 0.076 | 0.086 |
| 0.9 | 0.773 | 0.758 | 0.084 | 0.076 | 0.018 |
| 1.0 | 0.773 | 0.758 | 0.076 | 0.076 | 0.000 |

- The strict variant trades wrong answers for abstentions. At record rate 0.0 it removes 0.087 wrong answers and adds
  0.169 needless abstentions, so it pays if a wrong value costs more than about 1.9 needless abstentions.
- The variants meet at record rate 1.0. The missing piece is metadata, not a smarter model or policy.
- A floor of 0.076 remains for both. It comes from tier-A sources without `valid_from` (10% in this generator): one side of an
  equal-authority conflict disappears, or a regional rule loses to a dated global one. No rule can recover a date nobody recorded.
- "Newest" and "majority" are wrong on every equal-authority case, because they cannot abstain.

## Citation audit (300 answers)

| Evaluator | correctness (micro) | completeness (micro) | coverage | false support | false reject | kappa |
|---|---:|---:|---:|---:|---:|---:|
| adjudicated | 0.720 | 0.667 [0.638, 0.696] | 0.891 | 0 | 0 | 1 |
| word overlap | 0.625 | 0.737 [0.711, 0.770] | 0.891 | 0.314 | 0 | 0.766 |
| noisy judge | 0.703 | 0.676 [0.645, 0.705] | 0.891 | 0.182 | 0.047 | 0.782 |

- Coverage is identical for all evaluators, because it only counts markers. It exceeds true completeness by 0.22.
- Word overlap accepts outdated passages: only the number differs. It overstates completeness and, on joint claims,
  understates correctness, because one passage alone already passes the threshold and the other then looks irrelevant.
- The noisy judge lands within 0.01 of true completeness while 18% of the unsupported items it sees are labelled
  supported. False supports and false rejects cancel in the total. A good aggregate does not validate item labels, and
  the balance would break on a slice with a different defect rate.

## Hypothesis

Held: count-only, newest-only and marker syntax each fail at least one case. The Lesson 10.4 table alone guarantees the first two.
The informative results are the remaining error of the rule-based policy and the strict trade-off.

## Expected answers

- A future-effective source without `valid_from` passes rule 2. Rule 3 then drops it if a dated source of the same or a lower
  tier exists. If nothing is dated, rule 5 takes the higher version, and the future value is served.
- Perfect correctness with poor completeness: cite one claim well and leave the others bare (Knowledge Check 2: 1, 3/5, 3/5).
  Full coverage without support: one off-topic citation per claim.
