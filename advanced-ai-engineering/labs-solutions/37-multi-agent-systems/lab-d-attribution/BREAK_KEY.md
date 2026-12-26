# Lab D answer key

No planted bug in this lab. Reference run, 200 trajectories per cell, simulation only.
Base: 20 steps, 4 agents, judge noise 0.4, persistence 0.2, flake 0.02.

| method | step [95%] | agent | fix succeeds | mean calls |
|---|---:|---:|---:|---:|
| all-at-once | 0.30 [0.24, 0.37] | 0.47 | 0.25 | 1.0 |
| step-by-step | 0.34 [0.28, 0.41] | 0.47 | 0.25 | 6.0 |
| binary search | 0.40 [0.33, 0.47] | 0.52 | 0.32 | 4.3 |
| replay | 0.89 [0.83, 0.92] | 0.89 | 0.71 | 35.5 |

## Break

- Later symptom: all-at-once blames it in 51% of runs, binary search in 54%, step-by-step in
  3%, replay in 0%. Step accuracy of the first two falls to about 0.22.
- Persistence 0 / 0.2 / 0.6 / 0.9: replay step accuracy 1.00 / 0.89 / 0.28 / 0.04, with
  34.4 to 59 calls at persistence 0.2 and above. The judges do not change.
- Inconclusive share is about 0.55 at the base setting. The nondeterminism is the sampled
  re-execution of the faulty step (`persistence`) plus `flake`. Persistence 0.9 shows a low
  inconclusive share (0.23) while being almost always wrong: agreement is not correctness.
  With no persistence, flake alone leaves it at 0.07.

## Hypothesis

- "Agent accuracy exceeds step accuracy for every judge method": observed in every cell
  except where both are 1.00. Agent is derived from the step, so agent accuracy can never be
  lower; only the size of the gap was open.
- "Replay is more accurate at higher cost": held at persistence 0 and 0.2. **False** at 0.6
  (0.28 against 0.30 to 0.40) and at 0.9 (0.04). It is also false with a very good judge
  (noise 0.1: judges 1.00, replay 0.89). With the base setting replay is nondeterministic in
  over half the runs, so under the spec's rule the comparison there is **inconclusive**, not
  a win. A clean claim needs persistence and flake at 0, which a real model may not allow.

## Expected answers

- Fix success is below step accuracy because the repair is one more run of a step that can
  repeat its mistake.
- A rerun can succeed at a step that is not the cause when a later step can compensate. This
  chain of additions cannot, so the lab cannot show it; a real pipeline can.
- The incident: seed citation errors in about 30 trajectories with known owners, score the
  judge with a Wilson interval, and act only if the lower bound clears a threshold stated in
  advance.
