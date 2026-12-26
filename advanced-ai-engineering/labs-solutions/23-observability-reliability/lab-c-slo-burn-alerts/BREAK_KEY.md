# LAB C — instructor key

## Planted bug

`bugged_alerts.window_ratio` averages the per-minute error ratios instead of dividing the
summed bad events by the summed events. Every minute gets the same weight, whatever its
traffic. With steady traffic the two agree, so all the fault scenarios look right. With
uneven traffic a few failures in a quiet minute count as much as thousands of successes.
The reverse also happens: an outage in the busy minutes is diluted and pages late or never.

Fix: `sum(bad) / sum(total)`. The reference `bugged_alerts.py` is corrected.

How to find it: in the bursty healthy scenario the overall error ratio in `raw.jsonl` is far
below the 14.4% threshold, yet the rule fires.

## Observed reference results (10 seeds, 200 req/min, SLO 99%)

1-hour tier. Derived page time at 30% errors: 28.8 min.

| Fault | SLI that pages | Delay (min) | Within 20%? |
|---|---|---|---|
| provider_error | offered (also span_success 29.1) | 28.5 | yes |
| rejection | offered only | 28.5 | yes |
| stall | offered only | 29.9 | yes |
| timeout | offered (also span_success 37.5) | 36.9 | **no** (+28%) |
| exporter_loss | completeness only | 17.9 | (different ratio: 50% loss) |
| quality_regression | quality only | 89.2 | **no** (labels lag 60 min) |

Offered-SLI precision over the fault runs: 1.0. Recall: 1.0 for the four outcome faults.

Healthy and low-traffic runs (runs with at least one page, of 10):

| Scenario | Reference | With the planted bug |
|---|---|---|
| healthy_bursty | 0 | 10 |
| healthy_low_traffic (30/h, SLO 99.9%) | 9 | 9 |
| same, min_events 100 | 0 | 0 |
| outage_low_traffic | 10 | 10 |
| same, min_events 100 | 0 | 0 |

## On the hypothesis (CLM-040)

Only partly held. "Quality regression and exporter loss need their own SLIs" held. "Faults
alert within 20% of derived time" failed for timeouts: the derivation ignores the 10-minute
deadline before a timeout becomes a terminal event. It also fails for quality, whose labels
are late. Both follow from the delays set in the simulator: the flip is where the added
delay exceeds 20% of the derived time (about 5.8 min). Unfinished-request age is the
earlier signal for timeouts.

min_events = 100 removes every false low-traffic page and also every page during the real
outage, because a 30 req/h tenant never reaches 100 events in an hour. A good answer
combines a longer window, synthetics kept separate, or a count-based rule.
