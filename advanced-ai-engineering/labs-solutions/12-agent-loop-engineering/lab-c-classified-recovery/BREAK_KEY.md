# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted-bug file; BREAK is the
fault matrix and the low-value workload.

## Reference results (16 seeds, equal weight per fault)

Recoverable faults, pooled (n = 704 per policy):

| Policy | Verified | False success | Duplicate effects | Verified per USD | Mean utility (uUSD) |
|---|---:|---:|---:|---:|---:|
| none | 0 | 128 | 0 | 0.0 | -45753 |
| blind | 256 | 192 | 64 | 18.91 | -55597 |
| classified | 498 | 128 | 0 | 36.98 | 15244 |
| classified+self | 438 | 64 | 0 | 16.14 | 5486 |
| classified+external | 567 | 20 | 0 | 32.31 | 49928 |
| classified+oracle | 576 | 0 | 0 | 41.27 | 61991 |

Classified minus blind, verified per USD, 95% paired bootstrap over seeds:

| Slice | Interval | Reading |
|---|---|---|
| pooled | 17.4 to 18.8 | classified better |
| explicit transient | -3.3 to 0.8 | **no gain**; blind verifies 192 of 192, classified 178 |
| explicit permanent | 31.5 to 31.8 | blind never succeeds: it repeats a call that cannot work |
| implicit (both) | 0 to 0 | both fail completely: nobody questions the wrong value |
| unknown effect | 33.9 to 33.9 | blind duplicates the write whenever it had been applied |

## Did the hypothesis hold?

Pooled, yes. By slice, no: there is no gain on explicit transient faults and none on
implicit faults without feedback. Most of the pooled gain comes from slices where blind
retry cannot work by construction, and the pooled number depends on the equal fault mix.
If most faults were explicit and transient, the policies would be about equal.

Why classified loses 14 transient episodes: `internal` errors get 2 attempts, because
nothing says that they pass. Without an alternative tool, a longer outage then ends as
failed. The same rule saves money when the error is permanent.

## Self-reflection

With the assumed 60% hits and 20% false alarms, self-reflection lowers verified success
(438 against 498) and more than halves verified per USD. It halves false successes. It is
harmful even on healthy tasks (54 of 64 verified): a false alarm starts a retry, and two
in a row without an alternative end the episode. Sweep, mean utility in uUSD on half
corrupted and half healthy tasks, against external feedback at 51664:

| hit / false alarm | 0.3 / 0.3 | 0.6 / 0.2 | 0.9 / 0.2 | 0.9 / 0.05 | 1.0 / 0.0 |
|---|---:|---:|---:|---:|---:|
| self | -60219 | -25883 | 31609 | 44266 | 58570 |

Only perfect reflection beats a checker with 90% coverage here. This follows from the
assumed rates and prices. The transferable part is the break-even question.

External feedback also has a price: on faults without implicit errors it lowers verified
per USD (for example 52.6 against 62.5 on unknown effects). It wins on utility, because a
false success costs twice the task value.

## Low-value workload (12000 uUSD per task)

Every policy has negative utility. Oracle is best (-10854), then **no recovery** (-17323),
then classified (-20776), external (-21229), blind (-22802) and self (-39859). Classified
recovery still verifies more per USD (26.6 against 17.7 for blind) and loses more money
than giving up. Expected rule: before each move, compare its price with the value that is
still at stake, and stop when it does not pay.
