# LAB D — Trajectory Evaluation Under Load

**Hardware**: CPU
**Effort**: 3h (2.5h implementation, 0.5h analysis)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 12.6, Incident 12.1).

## PREDICT gate

Fill `report.md` §1-2 and commit before you run `experiments/run_load.py`. Name the
failure slice where you expect the two scores to rank the policies differently.

## Situation

Three recovery policies ran under the same load: `no_retry`, `blind_retry` and
`verify_first`. A dashboard ranks them by how often the final answer was right. You build
the scoring that uses the whole trajectory, and you check whether the ranking survives.

The simulator (`fixtures/loadsim.py`) is given. It produces one `Episode` for every
offered episode, including those that were rejected or still running when the window
closed. Read its docstring and the comments on `Span` and `Episode`.

## What to build (`starter/scoring.py`)

1. `outcome`, `final_answer_score`, `report`: count every offered episode exactly once.
2. `critical_path`, `attribute_time`: where did the time go when branches overlap?
3. `quantile`, `ranking`, `rank_disagreement`: compare policies, ties included.

## BREAK

The experiment damages the data in three ways and prints how many policy pairs change
order: it drops episodes without an answer, it drops failed attempts from the cost, and it
sums overlapping spans. For each, say whether the ranking changed and why. No change is a
valid result: it limits the claim.

Then use Incident 12.1. From `raw.jsonl`, find the episodes with more effects than
intended. Which number on the final-answer dashboard would have shown them?

## Run

```bash
cd 12-agent-loop-engineering/labs/lab-d-trajectory-evaluation
python -m pytest tests -q            # your starter/
python experiments/run_load.py       # results/<stamp>-load/
```

`busy` and `overload` use 8 workers at 0.5 and 0.8 episodes/s; `light` uses 16 workers at
0.3. Differences in success fraction up to 0.02 count as a tie.

## Coverage of §06

Covered: concurrency, task length, tool latency, effect class, fault injection, recovery
policy, and all dependent variables except two. `violations` is scored by your code but is
always 0 in the simulator, and tokens are recorded per span but not reported: every model
call uses the same number. Not covered: a real agent under real load. `report` works on any
trace you can convert into `Episode` objects.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
