# LAB E — Instructor Key

Open only after submitting the lab report. No planted bug in this lab.

Simulated slot outputs. Not results for Streaming Sortformer or for the linker cited in Lesson 7.5.

## Reference run (70 sessions of 240 s per turn style, threshold 0.6 from development sessions)

Ordinary turns:

| Arm | DER, up to 4 speakers | DER, above 4 | Miss / FA / confusion above 4 | Activity unchanged |
|---|---|---|---|---|
| slots as names | 0.059 | 0.392 | 0.035 / 0.020 / 0.338 | 70/70 |
| linker | 0.062 | 0.080 | 0.035 / 0.020 / 0.026 | 70/70 |
| linker, min_new 0 | 0.067 | 0.078 | 0.035 / 0.020 / 0.023 | 70/70 |
| linker, no cannot-link | 0.061 | 0.080 | 0.035 / 0.020 / 0.025 | 44/70 |
| true speaker per run | 0.056 | 0.061 | 0.036 / 0.020 / 0.005 | 25/70 |

Short turns:

| Arm | DER, up to 4 speakers | DER, above 4 | Miss / FA / confusion above 4 | Activity unchanged |
|---|---|---|---|---|
| slots as names | 0.396 | 0.629 | 0.161 / 0.096 / 0.372 | 70/70 |
| linker | 0.415 | 0.723 | 0.161 / 0.096 / 0.466 | 70/70 |
| linker, min_new 0 | 0.631 | 0.583 | 0.161 / 0.096 / 0.326 | 70/70 |
| linker, no cannot-link | 0.727 | 0.866 | 0.228 / 0.074 / 0.564 | 0/70 |
| true speaker per run | 0.282 | 0.283 | 0.181 / 0.088 / 0.014 | 0/70 |

**Hypothesis: held.** Confusion explains all of the DER increase above the cap (share 1.00 with ordinary
turns, 1.01 with short ones). Miss and FA are identical with the linker on, in every session. Two
remarks belong in a good report:

- The first half is partly built in: the simulator always finds a slot unless all four are busy.
- The second half is a theorem, not a finding. Miss and FA depend only on how many speakers are
  active in a frame. A linker keeps that count if and only if no two active runs share a label.
  Without the cannot-link rule only 44 of 70 sessions pass, and on short turns miss rises from
  0.161 to 0.228. A report that says "relabeling never changes miss" missed the condition.

**The spec's falsifier does not fire on short turns, and the linker still fails.** Miss and FA stay equal,
but DER above the cap goes *up*, from 0.629 to 0.723 (difference 95% interval +0.073 to +0.116).
Passing the invariant says that the linker is safe for activity. It does not say that the names are right.

- `min_new` = 15 frames is longer than every short turn (4 to 11 frames). Such runs may not open a
  label unless all others are forbidden, so the linker ends with 3.7 names too few.
- `min_new` = 0 helps above the cap (0.583) and hurts below it (0.631 against 0.415), because
  noisy vectors of short runs now open false labels. No single setting works: the vectors of
  sub-second runs are the limit, as in Lab B.

## Other expected answers

- DER by true count, slots as names: 0.06 at 2, 3, and 4 speakers, then 0.22 (5), 0.36 (6), 0.46 (8), 0.53 (10).
- Naming floor above the cap: 0.286 (ordinary). Measured confusion is 0.338. The rest comes from
  one slot changing hands several times.
- Below the cap the linker gains nothing and costs a little (0.059 to 0.062). A switch-on rule could use the
  number of labels that the linker itself opens and the share of runs longer than about 1.5 s.
- The oracle arm changes activity too: it may give two active runs the same true name.
