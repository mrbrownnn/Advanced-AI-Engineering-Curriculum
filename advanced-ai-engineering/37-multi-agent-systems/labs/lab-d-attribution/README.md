# LAB D — Trajectory Attribution Under Seeded Ground Truth

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 37.6, Incident 37.1).

## Situation

A judge says one agent causes most failures, and the team wants to rewrite it. Before anyone
does, measure how often that kind of judgement is right. You will seed one decisive error into
each trajectory, so the right answer is known, then score four ways of finding it.

The trajectories, the judge and the re-execution are scripted (`starter/env.py`). Read it
first. **Everything is a simulation.**

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

`attribution.py`: the Wilson interval, the trajectory log, all-at-once, step-by-step,
binary search, counterfactual replay, and the scorer. A method must not read
`traj.decisive` or `traj.symptom`.

## BREAK

1. Add a later, louder symptom (`later_symptom=True`). Which methods move their blame to it?
2. Raise `persistence`: the faulty step repeats its mistake when run again. What happens to
   replay, and what does `inconclusive` tell you? State the source of nondeterminism. If
   replay cannot be made deterministic, report the comparison as inconclusive.

## Coverage of the spec

| §06 item | Here | Not covered |
|---|---|---|
| Stable ids, one seeded decisive error | yes | logs of real agents |
| All-at-once, binary search, replay (plus step-by-step) | yes (scripted) | a real judge model |
| Length, agents, position, judge noise, later symptom | yes | several interacting errors |
| Accuracy at both levels with intervals, calls, fix success | yes | token cost per call |
| COLAB extension with a local judge | no | optional, on your own |

## Run

```bash
cd 37-multi-agent-systems/labs/lab-d-attribution
python -m pytest tests -q
python experiments/run_attribution.py     # results/<stamp>-attribution/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` directory
you cite.
