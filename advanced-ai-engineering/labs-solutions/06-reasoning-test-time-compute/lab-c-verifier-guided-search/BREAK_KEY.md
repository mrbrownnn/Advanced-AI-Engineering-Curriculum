# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. Numbers are from the reference run with default
arguments (250 items per condition). Simulation only.

## Planted bug

`starter/bugged_best_of_n.py` keeps verifier scores in a dictionary keyed by the answer text.
A score belongs to one state of one item. "12" may be right for one item and wrong for the
next, and two different chains of one item may both end in "12". So a later item is ranked with
scores that were computed for other items. Fix: key by `(item_id, path)`, or do not cache.

Why it looks healthy: every item gets an answer, scores lie in a normal range, and the first
few items are nearly correct because the dictionary is still empty. The saved calls look like a
success. Measured on 250 items of the `good` condition:

| n | verifier calls, faulty / predicted | accuracy, faulty | accuracy, repaired |
|---|---|---|---|
| 2 | 40 / 500 | .308 | .412 |
| 8 | 40 / 2000 | .192 | .644 |
| 16 | 40 / 4000 | .144 | .776 |

Evidence a learner can find: only 40 calls (the number of different answers) whatever n is;
accuracy falls as n grows; reversing the traffic changes answers; a fresh verifier call
disagrees with the reported score.

## Did the hypothesis hold?

Partly. Guided search wins with a good verifier and loses with a blind or strongly gamed one.
But "only where discrimination remains adequate" needs care: a weak verifier (AUROC .72) used
as an *outcome* judge does not beat the equal-work vote at n=4, 8 or 16, while the same weak
verifier used at every *step* does, for the two wider beams.

| Condition | AUROC | best-of-16 selected, minus vote | beam (5,3) selected, minus vote |
|---|---|---|---|
| good | .92 | .78, +.296 [+.240, +.352] | .96, +.484 [+.424, +.544] |
| weak | .72 | .52, +.044 [-.020, +.108] | .74, +.264 [+.200, +.332] |
| blind | .49 | .30, -.180 [-.240, -.120] | .27, -.204 [-.268, -.140] |
| adversarial-1 | .83 | .64, +.160 [+.096, +.224] | .85, +.376 [+.312, +.440] |
| adversarial-2 | .59 | .12, -.364 [-.428, -.296] | .13, -.344 [-.408, -.280] |
| ood | .70 | .50, +.020 [-.040, +.084] | .66, +.184 [+.120, +.248] |

Discrimination, noise and persuasion are inputs. That a blind verifier cannot help follows
from them. The equal-work crossing points do not follow at a glance. Search also needs more
sequential rounds: 8 against 5 for best-of-n and 4 for the vote.

## BREAK answers

2. `adversarial-2`, best-of-1 to best-of-16: oracle .31 to .91, selected .31 to .12, mean
   score .58 to .99. Persuasive states are 99% of the high-scoring false positives. Raising
   the threshold does not help: at 0.9, accuracy of delivered answers is .16. For `good`, the
   same threshold gives 1.00 on the 32% of items it still answers.
3. The gap grows by +.595 [+.526, +.664] in `adversarial-2` and by +.352 [+.286, +.417] in
   `blind`, where nothing is persuasive. Picking the maximum of many noisy scores raises the
   score by itself. So a growing gap alone does not prove gaming. Extra evidence: a repeated
   exploitable feature in the selected false positives (99% against 0%), and selected accuracy
   that *falls* under pressure instead of staying flat (.31 to .12 against .31 to .30).
   For `good` the growth is -.000 [-.052, +.049].
4. Beam (2,1), `good`: 40 pruned on track, 61 never proposed: propose more. Beam (3,2),
   `adversarial-2`: 94 pruned on track, 69 lost in selection, 24 never proposed: repair the
   verifier.
