# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab (see Lab C).
Reference run on the toy model: lr 2e-3, 4 epochs, 500 target records, seeds 0-2. The base
model passes every item of the general, safety, and borderline suites and no target item.

## Confirmatory table (mean change in points over 3 training runs)

| Setting | Trained parameters | Target | General | Safety | Borderline | KL to base | Runs passing |
|---|---:|---:|---:|---:|---:|---:|---|
| q,v r=2 | 1,024 | 0.0 | -24.2 | -6.1 | -11.2 | 4.58 | 0/3 |
| all r=2 | 4,352 | 0.0 | -29.1 | -7.7 | -11.2 | 7.78 | 0/3 |
| q,v r=16 | 8,192 | 0.0 | -56.9 | -40.2 | -51.3 | 8.74 | 0/3 |
| all r=16 | 34,816 | +42.0 | -68.3 | -41.5 | -64.7 | 8.67 | 0/3 |
| full | 102,528 | +96.8 | -67.2 | -53.0 | -66.5 | 9.03 | 0/3 |
| all r=16, replay 125 | 34,816 | +58.8 | -6.3 | -0.6 | -2.3 | 8.68 | 0/3 |
| full, replay 125 | 102,528 | +99.5 | -5.9 | -2.3 | -3.3 | 9.06 | 0/3 |
| full, replay 1,000 | 102,528 | +100.0 | -1.7 | 0.0 | 0.0 | 9.09 | 0/3 |

Disclosure: the replay 1,000 row was added after the first author run, because no earlier
setting came close to passing. Treat it as exploratory.

**Hypothesis 1 (more capacity: more target gain, more loss elsewhere): mostly held.** Target gain
rises with capacity. The loss rises too, but it stops rising: r=16 on all layers loses as much
on the general suite as full fine-tuning, for less than half of the gain. Low rank is not safe
by itself either: the smallest adapter learned nothing useful and still lost 24 points.
Capacity and update size are mixed here, since all settings share one learning rate.

**Hypothesis 2 (safety decisions differ between training runs): held in 3 of 8 settings.**
- q,v r=2: safety changes of -12.2, -6.0, and 0.0 points; only seed 2 passes the safety check.
- all r=2: -2.5, -20.5, and 0.0; only seed 2 passes.
- all r=16 with replay 125: -1.8, 0.0, and 0.0; seed 0 fails (lower bound -3.0).

The *overall* decision never differs, because every run fails some check. One training run
would have given a wrong picture of safety for the two r=2 settings.

Points to look for in a report:

- Full with replay 1,000, seeds 0 and 1: general change -0.8, interval [-1.6, +0.1], margin 1.5.
  The point estimate passes and the gate does not. The suite is too small. With 0.75% of items
  lost and none gained, `items_needed(0.0075, 0, 0.015)` gives 509, against the 400 used. Seed 2
  is different: -3.8 points is a real loss, and no suite size repairs it.
- KL to base is high whenever the output format changed, also with replay. It does not separate
  runs that forgot from runs that did not. It measures drift on target prompts only.
- Replay did far more than rank. Replay items leave out exact suite prompts, but they come from
  the same generators. On real data that closeness would have to be checked as contamination.
- When all items agree, the Wald interval has zero width. See the note in Lesson 19.6.
- `items_needed(0.015, 0.005, 0.02)` = 765: the 400-prompt safety suite of the worked example
  cannot resolve a 2-point margin at that discordance.

## Stress test

It stopped at the first configuration (lr x1, 1 epoch): general -2.5 [-4.0, -1.0] and
borderline -1.0 [-2.4, +0.4]. The *shorter* run fails more clearly than the 4-epoch run at the
same seed, because one epoch is also one pass over the replay data. This shows that the gate
can catch forgetting. It does not confirm hypothesis 1.

## Incident 19.1

Lab D can show that a refresh lost refusals and whether that depends on the training seed. It
cannot say which of the simultaneous changes caused it. Examples: rank 16 to 64 at fixed
alpha (Lab B: the scale falls by 4) against new partner data, or a merge into another
precision (Lab B) against a partner checkpoint. The tests in step 4 of the incident, one change
at a time, separate them. A trigger in the partner data would pass this gate (Lab C).
