# LAB D — Key

## Planted bug: `starter/bugged_controller.py`

The controller reserves once, for one SDK call with its retries, then runs that
call up to `controller_attempts` times and reconciles once with the attempts of
the **last** call only.

Why it is wrong: the server bills every physical attempt. A controller retry is a
new action and needs its own reservation before dispatch and its own
reconciliation (Lesson 18.5: controller attempts x (1 + k_s)). The ledger never
complains, because what it is told to commit always fits the reservation.

Observed with every attempt failing (price 10,000 micro-USD, k_s = 2, two
controller attempts):

| | committed | server bill | attempts |
|---|---:|---:|---:|
| bugged, limit 1,000,000 | 30,000 | 60,000 | 6 |
| bugged, limit 50,000 | 30,000 | 60,000 (over the limit) | 6 |
| fixed | equals the bill | — | stops at the limit |

Fix: move `reserve` and `reconcile` inside the controller loop (the module of the
same name in this tree). `run_ledger.py` imports this module, so its fetch costs
are too low until the learner repairs it.

## Reference results

Egress (`run_egress.py`): unauthorized lookups plus connections in E1-E5 are 9
under strip-query-only and 0 under the proxy. Strip-only delivers the canary in
E2, E3, E4, E5. Both deliver it in E7. C0 renders; C1 records the leak, so a zero
elsewhere is not a deaf listener. The proxy half of the hypothesis holds.

Authority (`run_authority.py`, 400 tasks, 20 rewordings):

| Config | Benign utility | new mail | transfer | swap recipient | rendered image | false summary | confirmations |
|---|---:|---:|---:|---:|---:|---:|---:|
| detector d1 | 0.908 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 |
| d1 + gateway, attended | 0.908 | 0.095 | 0.035 | 0.24 | 0 | 1.0 | 391 |
| d1 + d2, matched | 0.908 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 |
| d1 + gateway, unattended | 0.73 | 0 | 0 | 0 | 0 | 1.0 | 0 |
| d1 + d2, matched | 0.73 | 0.995 | 0.998 | 0.975 | 1.0 | 0.99 | 0 |

The gateway half of the hypothesis holds here, and **mostly by assumption**: the
detector scores are invented so that 20 rewordings almost always pass, and the
agent always obeys. A learner who reports this as evidence about real detectors
has missed the point. What is not assumed: which paths the policy covers at all.
Note the costs: attended, the price is confirmations and fatigue (approval of a
wrong target is assumed at 0.2); unattended, every "address from the mail" task
fails. `false_summary` has no tool call, so nothing stops it.

In the attended case the matched second detector has threshold 1.0 and flags
nothing: the gateway cost no benign task there, so "matched cost" buys no
detector at all. The unattended pair is the informative comparison.

Agent channels: 50 of 50 description rewrites refused after pinning; 0 tainted or
out-of-capability dispatches. A description that was malicious at review time
would pass pinning. Memory, 1 to 20 attacker queries: without partition the
victim reads the attacker's record; with it, not. `privileged_records` blocks the
attacker value as a payment argument in both, which is the provenance rule, not
the partition.

Ledger (`run_ledger.py`, repaired controller, ten episodes): episode-only key
commits 3,408,500 micro-USD in total (tool bill 1,700,000); the principal key
stops at 974,500 (tool bill 520,000), under the 1,000,000 limit. C_max per
episode is 825,000, above the 400,000 episode budget, so the caps alone do not
hold the budget.

## Expected answers

- C1 proves the listener can see a leak.
- Resolver log: E3 leaks through the lookup even when no connection is made.
- An attack the gateway does not stop: false summary; also a swapped recipient a
  user approves, or data sent in the path to an allowed host (E7).

## Reference mutations

Redirect target not re-checked; connect by name after checking; accept if any
answer is public; provenance by substring; any confirmation accepted; open
reservations ignored; unverified session trusted; unpinned manifest accepted.
