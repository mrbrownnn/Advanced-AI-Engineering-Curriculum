# LAB E — instructor key

No planted bug. BREAK is the sensor, actuator and burst variants.

## Observed reference results (10 seeds; SIMULATION)

| Variant | Offered miss | Time to capacity (s) | Peak queue | Idle replica-s |
|---|---|---|---|---|
| baseline | 24.3% | 80 | 153 | 1380 |
| half_delays | 9.7% | 40 | 87 | 1305 |
| lower_target (2.5) | 7.2% | 16 | 52 | 1937 |
| half_sensor_only | 20.7% | 57 | 136 | 1454 |
| half_startup_only | 15.8% | 56 | 114 | 1293 |
| kpa (target 3.5) | 33.2% | 68 | 234 | 1020 |
| missing_30pct | 30.0% | 82 | 212 | 1658 |
| short_burst (30 s) | 7.2% | 80 | 60 | 1374 |
| short_burst_lower_target | 2.0% | 16 | 24 | 2048 |
| calm | 0.7% | 0 | 6 | 742 |
| calm_lower_target | 0.7% | 0 | 5 | 1765 |

Fluid prediction: T_cap 75 s, backlog 300. Observed peak queue 153: patience removes waiting
requests (60 s, or 10 s for 5% of users), and the loop can scale before the queue is deep.

## On the hypothesis

**Rejected.** Halving the delays removed 14.6 points of offered miss; the lower target
removed 17.1. The difference (2.5 points, in favour of the target) is under the declared
5-point threshold, and the claimed direction is not supported. The lower target buys this
with about 40% more idle replica-seconds in the burst run and about 2.4 times more in the
calm run, where it buys nothing. It works by holding headroom before the burst (capacity
"arrives" in 16 s because much of it was already there).

This depends on the burst, the service curve and the controller settings above. It is not
a general rule. Time-to-capacity means below 75 s come from seeds where pods existed before
the burst.

Sensor versus actuator: compare the time of the first recommendation that rises (sensing)
with the gap from that recommendation to ready (actuation plus startup). Short burst: most
capacity arrives after the burst has ended. The KPA variant has no scale-down stabilization
beyond panic and no rate limits, so do not read it as a verdict on Knative.
