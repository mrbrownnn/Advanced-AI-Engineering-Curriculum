# LAB D — instructor key

No planted bug. BREAK is the mix shift, novel failure and rubric change in the fixture.

## Observed reference results (30 seeds, 4,000 responses per week)

Tolerance declared in advance: |mean corrected - truth| <= 0.02. Calibration size 2400 below.

| Week | Change | Truth | Raw | Corrected | Audited | Interval coverage (150 / 600 / 2400) |
|---|---|---|---|---|---|---|
| 0-3 | none | 0.88 | 0.83 | 0.88 | 0.88 | 0.97-1.0 / 0.87-0.93 / 1.0 |
| 4 | known kinds, new mix | 0.850 | 0.828 | 0.875 | 0.852 | 0.87 / 0.73 / 0.50 |
| 5-6 | judge-accepted novel kind | 0.82 | 0.86 | 0.92 | 0.82 | 0.17 / 0.0 / 0.0 |
| 7 | rubric v2 | 0.88 | 0.73 | 0.74 | 0.88 | 0.03 / 0.0 / 0.0 |

Complaint delay (cohort of 40,000; true bad rate 12.2%): naive 4.8 / 9.1 / 11.6% at day
1 / 7 / 30; adjusted 11.9 / 12.1 / 12.2%.

## Reading

CLM-041 as worded ("tracks before a new judge-accepted failure, diverges after") is only
partly right. It already diverged at week 4, with no new failure kind: q0 is an average over
failure kinds, so a different mix of **known** kinds changes it. This follows from the
formula and from the fixture's two different catch rates; with equal catch rates week 4
would track. A small calibration set covers week 4 more often only because its interval is
wide. At weeks 5-7 the narrow intervals are the most wrong.

The rubric change makes a truth-stable week look like a collapse. The discriminating
measurement is the audit (truth flat) plus the rubric version on each evaluation event.
Recalibrating on v2 repairs week 7. It does not repair a failure kind the judge accepts
and the calibration set does not contain.
