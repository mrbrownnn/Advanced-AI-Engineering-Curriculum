# LAB D key (instructor)

No planted-bug file in this lab.

## Observed reference results (SIMULATED traffic)

`experiments/run_pipeline.py`, 12 traffic seeds, margin 0.03. "Blocked" is out of 12.

| Candidate (fault) | change in conditional quality | change in offered success | accepted-only suite | offered suite | trajectory audit |
|---|---:|---:|---:|---:|---:|
| timeout, refusal, invalid output, tool failure, abandonment: hard requests | +0.028 | -0.092 | 0 | 12 | 12 |
| the same five: random requests | -0.001 | -0.108 | 0 | 12 | 12 |
| slow, retry storm | -0.09 to -0.11 | -0.09 to -0.11 | 12 | 12 | 12 |
| duplicate effect | 0 | 0 | 0 | 0 | 10 and 11 |
| incident | +0.107 | -0.024 | 0 | 0 | 7 |
| same, better (clean) | 0 and +0.096 | 0 and +0.095 | 0 | 0 | 0 |

(Here "quality" means share of good outcomes, among accepted or among offered.)

Funnel (cost units invented):

| Stage | cost | found | unique | false blocks | unstable candidates |
|---|---:|---:|---:|---:|---:|
| contract | 2 | 24 | 3 | 0 | 0 |
| accepted-only suite | 40 | 48 | 0 | 0 | 0 |
| offered suite | 40 | 168 | 0 | 0 | 0 |
| trajectory audit | 120 | 196 | 7 | 0 | 3 |

Mean cost to detect 66.9. Five escapes, all `incident`. The offered suite has zero
unique yield only because the audit also sees everything it sees, at three times the
price. That does not make it removable (Lesson 15.6).

Online, users assigned, 12 seeds:

| Scenario | B - A session success | SRM flags | Decisions |
|---|---:|---:|---|
| incident | -0.048 | 0 | 11 HOLD, 1 ROLLBACK |
| better | +0.175 | 0 | 12 PROMOTE |
| abandonment, B's abandoned users not logged | +0.065 | 12 | 12 INVALID |
| incident with request-level assignment (74% of users see both) | -0.023 | 0 | 10 HOLD, 2 PROMOTE |

Standard error of offered success for the baseline: 0.0155 per document, 0.0154 per
user block. Here they barely differ, because the simulated user effect is weak. State
the block key anyway; do not claim clustering always matters.

The hypothesis **held**: accepted-only scoring hides timeouts, refusals, invalid
outputs, tool failures and abandonment, and can even improve while offered success
falls. Much of this follows from the definitions, since a request that is not accepted
leaves the conditional denominator. What the run adds: offered accounting by terminal
state also misses duplicate effects, and a real but smaller-than-margin loss
(`incident`) passes the offered suite in all 12 seeds.

## Expected answers

- `incident`: higher quality on completed work, more timeouts on hard requests. The
  margin, a product choice made before results, is what lets it through offline. The
  honest remedies are a tighter predeclared margin with more users, a completion or
  latency guardrail, or a hard-request slice. Not moving the margin after seeing this.
- SRM makes the experiment unreadable. Do not analyse the difference it reports.
- Request-level assignment puts both systems inside one user's sessions, which dilutes
  the measured effect.
