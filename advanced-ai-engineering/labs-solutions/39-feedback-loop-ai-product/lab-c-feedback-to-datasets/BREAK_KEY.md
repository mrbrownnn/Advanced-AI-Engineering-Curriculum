# LAB C — Instructor / BREAK key (synthetic simulator)

Open only after submitting the lab report.

## Planted bug

`starter/bugged_split.py` excludes by trace, and by (user, source) for users whose own
trace is in the eval set. The contract is about content: the same `source_id` answered
for another user still goes to training. Popular sources recur, so eval content leaks
into training. It is wrong because the eval score then measures recall of trained
content. Manifest counts and the snapshot cut look normal.

Find it: intersect train and eval by `trace_id` (empty), then by `source_id` (not empty).
On 8,000 exposures with 1 in 15 votes held out, 304 training votes share a source with
evaluation. Fix: hold out the set of eval `source_id` values. The corrected module is
`bugged_split.py` in this folder. `trace_id` must stay excluded too.

## Reference results (experiment run on the corrected split)

Precision, budget 300: random 0.347 [0.295, 0.402], thumbs-down 0.650 [0.594, 0.702],
regenerate 0.403 [0.349, 0.460]. Policy slice: random 0.28, thumbs-down 0.09.
Prevalence: true 0.334; unweighted eval set 0.467; reweighted 0.373 (0.347 at budget
100, 0.339 at 1000). The simulated rater errs 5% of the time, which alone moves a 0.334
rate to about 0.35.

Training votes, mean of 5 seeds:

| attack / filter | poisoned share of train | poisoned removed | legitimate votes lost |
|---|---:|---:|---:|
| none / caps+age+rate (20, 1.5 d, 30) | 0 | — | 13.6% |
| burst / none | 0.34 | 0 | 0 |
| burst / caps+age+rate | 0 | 100% | 13.6% |
| sleeper / caps+age+rate | 0.37 | 0% | 13.6% |
| sleeper / tight caps (2, 1.5 d, 3) | 0.39 | 33% | 45% |

Edit cost AUC for "violates a preference", by share of fine answers that get added
content: 0 → 1.00, 0.25 → 0.78, 0.5 → 0.48, 0.75 → 0.28, 1.0 → 0.00.

## Verdict on the hypothesis

- "Thumbs-down precision exceeds the random defect rate": held overall, **failed in the
  policy slice**, where the simulator has users downvote correct refusals. An overall
  number hides that.
- "Caps and account filters cut poisoned labels while removing few legitimate ones":
  the cut held only for the burst attack. It **failed** for the sleeper attack. The loss
  of legitimate votes was 13.6% at these settings, which is not "few": voting is
  heavy-tailed, so the cap removes real heavy users. A learner who declared under 5%
  should report a miss and try other settings.
- The AUC curve follows from how the edits were generated. It shows the mechanism
  (length of added content swamps short corrections), not a rate for real users.

## Expected answers

- The sleeper attack passes because each account is old, slow and under every cap.
  Signals across accounts (shared content, timing, agreement with adjudication) are
  needed; the three rules look at one account at a time.
- With more poisoned "up" votes the class ratio moves, so `lambda_D` moves too.
