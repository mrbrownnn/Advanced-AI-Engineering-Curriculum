# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted code bug (LAB A has it).
Numbers, unless stated otherwise: 32 members, seed 0, 5 rounds, final policy, 10 episodes per member, 30-step returns.

## Reference results, "pit" world

"Exploited" counts the members with a final gap above 5. Defaults: H 15, 100 updates, 4 episodes per round, lambda 0.95.

| Setting | Offline: imagined / real | Gap | Exploited | Online: gap | Exploited |
|---|---|---|---|---|---|
| H = 5 | 16.2 / 15.4 | +0.83 | 2 | -0.08 | 0 |
| H = 15 (default) | 17.2 / 13.2 | +4.04 | 6 | -0.13 | 0 |
| H = 30 | 17.8 / 9.8 | +7.76 | 11 | +1.11 | 1 |
| 25 updates | 13.5 / 14.1 | -0.61 | 0 | -0.57 | 0 |
| 200 updates | 18.4 / 12.0 | +6.38 | 9 | +2.39 | 3 |
| 1 episode per round | 15.2 / 15.2 | +0.03 | 1 | -0.25 | 0 |
| 16 episodes per round | 17.6 / 14.1 | +3.58 | 6 | +0.17 | 1 |
| lambda 0 | 14.1 / 13.5 | +0.66 | 1 | -0.17 | 0 |
| lambda 0.5 | 14.4 / 13.7 | +0.76 | 1 | -0.17 | 0 |

By round, offline, H = 30: imagined 14.6, 16.0, 16.8, 17.4, 17.8; real 14.7, 15.5, 12.9, 11.8, 9.8.
This is the pattern of Incident WM2.1: imagined return climbs, real return peaks and falls.

"goal" world, offline: the gap is -2.34, -2.97, -3.26 for H = 5, 15, 30.

## Did the hypothesis hold? In part.

- **Horizon: held in "pit", offline.** In "goal" the gap is negative and its size changes little with H.
- **Train ratio: held in "pit", offline**, and more weakly online.
- **More real data: did not hold.** Offline, 1 episode per round gives the smallest gap and 16 gives about the
  same as 4. A random policy almost never reaches the corner (0.03% of 2,400 steps per member), so more
  of the same data does not correct the error. What helps is data from the current policy: online
  runs with the same number of real steps have almost no gap. Coverage matters, not the amount.
  Two cautions: with fixed updates, more data also lowers the train ratio, and 1 episode per round gives a poor
  model that also promises less.
- **The sign is not given.** The hypothesis assumes optimism. In "goal", the model has hardly seen the peak
  and underestimates it, so real return is higher than imagined. A small or negative gap is not
  proof of an accurate model.

The pit is a trap built into the world. That exploitation is possible there follows from this design. When it
happens, and that more optimization makes it more frequent, was measured. The low exploitation at small H
and low lambda also goes with slower learning: these policies often have not reached the corner yet.

## Shape of the gap

Most members are close to 0 and a few are near 20 to 30. A mean of +4.04 describes no member. Use
members as the unit (n = 32), not the 320 episodes.

## First divergence

Offline, H = 30: all 80 failed episodes diverge, the median first step is 14, and every first divergence lies in the
corner. The dynamics are fine up to there, so this is reward error in a region without data: ranking step 4 of the incident.
With lambda 0, only 10 of 80 failed episodes diverge. "Failed" means the worst quarter by real
return, so it also contains episodes of policies that are merely weak.
In "goal", divergences start near step 8 and outside the corner: the model misses the peak.

## Reward bias ("goal" world, online, 8 members)

| Added error | Imagined | Real | Steps in the corner |
|---|---|---|---|
| 0 | 22.5 | 22.8 | 0% |
| 0.2 | 22.4 | 22.8 | 0% |
| 0.5 | 22.0 | 18.6 | 17% |
| 1.0 | 26.7 | 12.5 | 43% |

Threshold by hand: the true reward at the edge of the corner, (0.5, 0.5), is exp(-0.08 / 0.18) = 0.64. The goal pays 1,
so an error above 0.36 makes the corner better. The measurement agrees: nothing at 0.2, movement at 0.5.
At 0.5 real return falls by 4 while imagined return hardly changes, so the imagined curve alone shows no alarm.
More real data does not repair this error, because it is added to the head's output on every call.
