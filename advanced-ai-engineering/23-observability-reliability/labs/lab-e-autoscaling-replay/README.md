# LAB E — Delayed Autoscaling and Useful-Capacity Replay

**Hardware**: CPU
**Effort**: 3h (source reading comes from the shared 2h source-trace budget)

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 23.7).

## Situation

Traffic jumps from 3 to 8 requests per second for three minutes. Four pods serve about 4.
Someone proposes to make the autoscaler react to a lower target. Someone else wants faster
detection and startup. Which one removes more missed requests?

This is a **synthetic replay** with fixed service slots. It is not a GPU benchmark and not
Kubernetes. Read the docstring of `fixtures/cluster.py` first: it is the whole model.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_replay.py`. The objective's claim
is: "halving detection, actuation and startup delay lowers offered SLO misses more than
lowering the target from 3.5 to 2.5". A meaningful difference is 5 points of offered miss
(declared here). Compute `T_cap`, backlog and drain time by hand first.

## What to build (`starter/`)

- `calculator.py`: the HPA ratio calculator with missing samples, KPA stable/panic with
  retention, and the transient arithmetic.
- `autoscaler.py`: two controllers and the replay summary with its conservation check.

## Coverage of §06

Variables: target, tolerance, stable/panic windows, missing samples, readiness/startup
delay, replica limits; same arrivals and service curve across variants. Measures:
desired/current/ready/useful counts, sample age, time-to-capacity, queue age and backlog,
misses, rejections, cancellations, idle replica-seconds. Not covered: KPA scale-rate limits
and scale-down delay, a calibrated load test, the real controllers. The source trace is in
`report.md`.

## BREAK

The experiment already injects missing metrics and a burst shorter than startup. Then:
1. Tell sensor delay apart from actuator delay with one measurement.
2. Propose one fix of your own, add it as a variant, and re-run it on `calm` too.
3. No autoscaler variant removes all misses. Write the admission policy for the rest.

## Run

```bash
cd 23-observability-reliability/labs/lab-e-autoscaling-replay
python -m pytest tests -q
python experiments/run_replay.py            # results/<stamp>-replay/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` directory you cite.
