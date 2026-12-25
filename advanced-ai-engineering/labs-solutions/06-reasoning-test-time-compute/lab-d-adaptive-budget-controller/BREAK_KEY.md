# LAB D — Instructor Key

Open only after submitting the lab report. This lab has no planted bug; the module's planted
bug is in Lab C. Numbers are from the reference run with default arguments (6000 requests per
population, 6 workers, deadline 8 s, group drop limit .02). Simulation only.

## Did the hypothesis hold?

Mostly no. The workload was not adjusted to change this.

| Proxy router, budget | work | accuracy | best feature-free mix | gain | group limit |
|---|---|---|---|---|---|
| 1.5 | 1.39 | .547 | .555 | -.007 [-.012, -.003] | ok |
| 2.0 | 1.95 | .592 | .592 | +.001 [-.007, +.008] | g1 regressed |
| 3.0 | 2.93 | .667 | .657 | +.010 [+.003, +.019] | g1 regressed |
| 4.0 | 3.90 | .727 | .721 | +.005 [-.002, +.012] | ok |

The only gain whose interval excludes zero, at budget 3, breaks the subgroup constraint. With
three other pairs of seeds, the budget-3 gain was +.017, +.020 and +.021, and g1 regressed each
time. So the pattern is stable, and no budget gives a creditable gain with an interval above zero.

Why the router can lose to a policy with no features: it must send a whole bin to one strategy,
while the mix may split its traffic and spend the budget exactly. A useful improvement is to
let the router flip a coin inside one bin. A second reason: the value table is an estimate, so
the best-looking routes are partly chosen for their noise.

## BREAK answers

1. `catalog_tag` comes from `catalog_build`, then `nightly_grades`, then the request's own
   outcome. Its gain is +.195 at budget 3, twenty times the proxy's. It is available after 1 ms,
   so a check of timestamps passes it. A gain that is far too good, on a feature nobody can
   explain, is the warning sign. The audit keeps `prompt_tokens` and `hardness_proxy`;
   `draft_agreement` is late; `final_score` is late and leaks. `prompt_tokens` is legal and
   useless: every gain on the test population is between -.011 and +.002.
2. The leaked label describes the same request, so it stays right in any period (+.197 when
   shifted). At deployment the label does not exist yet. The honest proxy turns negative under
   shift: -.013, -.014, -.013, -.026 at the four budgets.
3. The proxy reads g1 requests as easier than they are. In bin 0, mean hidden hardness is .19
   for g0 and .29 for g1; in bin 1 it is .31 and .51. g1 is sent to `direct` too often. In the
   steady loaded test (0.8 rps) g1 gets .62 under the router and .68 under the uniform mix.
4. Steady 0.8 rps: router .551 correct answers per second, uniform .542, direct .436. Steady
   1.5 rps: router and uniform are equal at .999, and the router delivers less (.968 against
   .988). Steady 1.9 rps: 1.050, 1.055 and 1.032, so the gain is gone while 29% of the router's
   work is wasted. Bursts at the same mean rate reverse the ranking: at 0.8 rps direct delivers
   .440 and the router .326, with 54% of the router's work spent on cancelled requests. At
   1.5 rps it is .824 against .195.

Average utilization does not show the problem: it is .34 for the router in the 0.8 rps burst.

Exact early stop, six votes: 1.65 votes saved per item at p=.9, .76 at .6 and .26 at .3. It never
changes the answer. Samples must be drawn one after another to save them, which lengthens the
critical path.
