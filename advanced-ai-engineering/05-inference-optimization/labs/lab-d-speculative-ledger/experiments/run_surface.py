"""Lab D experiment 2: the reward/cost surface and a policy tested on held-out prompts.

Tokens are really sampled from toy models through your verify(). TIMES ARE SIMULATED with
toy_lm.Times, so every speed number is a result about those assumptions.

    python experiments/run_surface.py
"""
import pathlib
import sys
from dataclasses import asdict

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from engine import generate  # noqa: E402
from ledger import (acceptance_per_proposed, choose_gamma, iid_speedup, max_concurrency,  # noqa: E402
                    mean_cycle_ratio, ms_per_token, speedup_interval)
from toy_lm import DOMAINS, Times, draft_table, tables  # noqa: E402

GAMMAS, BATCHES, PROMPTS, MAX_NEW = (1, 2, 4, 8), (1, 16, 64), 24, 48
DRAFTS = {"small draft": Times(), "expensive draft": Times(draft_base=10.0, draft_per_token=0.15)}
# Assumed memory, GB: device, target weights, target state per request, draft weights, draft state.
MEMORY = (24.0, 14.0, 0.25, 1.5, 0.03)

target, unrelated = tables()
rows, surface, policy = [], {}, {}
for domain, (low, high) in DOMAINS.items():
    mismatch = np.random.default_rng(9).uniform(low, high, 2 * PROMPTS)
    for draft_name, times in DRAFTS.items():
        for batch in BATCHES:
            base = times.target_step(batch)
            choose, held = {}, {}
            for gamma in GAMMAS:
                cycles = []
                for prompt in range(2 * PROMPTS):
                    q = draft_table(target, unrelated, mismatch[prompt])
                    cycles += generate(target, q, gamma, MAX_NEW, times, batch, prompt)[1]
                rows += [{"domain": domain, "draft": draft_name, "batch": batch, **asdict(c)} for c in cycles]
                choose[gamma] = [c for c in cycles if c.prompt < PROMPTS]
                held[gamma] = [c for c in cycles if c.prompt >= PROMPTS]
                point, lo, hi = speedup_interval(cycles, base)
                alpha = sum(c.accepted for c in cycles) / sum(min(c.accepted + 1, gamma) for c in cycles)
                surface[f"{domain} / {draft_name} / batch {batch} / gamma {gamma}"] = {
                    "accepted_per_proposed": acceptance_per_proposed(cycles), "accepted_per_tested": alpha,
                    "sum_T_over_sum_A": ms_per_token(cycles), "mean_T_over_A": mean_cycle_ratio(cycles),
                    "speedup": point, "ci95": [lo, hi],
                    "iid_speedup": iid_speedup(alpha, gamma, times.draft(1, batch) / base),
                    "longest_gap_ms": max(c.total_ms for c in cycles)}
            pick = choose_gamma(choose, base)
            check = speedup_interval(held[pick], base) if pick else (1.0, 1.0, 1.0)
            policy[f"{domain} / {draft_name} / batch {batch}"] = {
                "gamma": pick, "held_out_speedup": check[0], "held_out_ci95": list(check[1:])}

for key, s in surface.items():
    print(f"{key:48s} acc/proposed {s['accepted_per_proposed']:.2f}  sumT/sumA {s['sum_T_over_sum_A']:6.2f}  "
          f"mean T/A {s['mean_T_over_A']:6.2f} ms  speedup {s['speedup']:.2f} "
          f"[{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]  i.i.d. {s['iid_speedup']:.2f}")
for key, p in policy.items():
    print(f"policy {key:40s} gamma={p['gamma']}  held-out speedup {p['held_out_speedup']:.2f}")
device, weights, state, draft_weights, draft_state = MEMORY
plain = max_concurrency(device, weights, state)
spec = max_concurrency(device, weights + draft_weights, state + draft_state)
print(f"assumed memory: {plain} concurrent requests without a draft, {spec} with one")
path = labkit.write_run(LAB, "surface", rows, {
    "question": "Where does committed reward pay for draft, verification and bookkeeping time?",
    "workload": {"configuration": f"toy Markov models, {2 * PROMPTS} prompts x {MAX_NEW} tokens per cell; "
                                  f"{ {k: asdict(v) for k, v in DRAFTS.items()} }"},
    "aggregated_metrics": {"surface": surface, "policy": policy, "concurrency": {"plain": plain, "speculative": spec}},
    "confidence": {"method": "bootstrap over prompts", "confidence_level": 0.95, "intervals": "inside surface"},
    "known_limitations": ["all times are simulated from toy_lm.Times", "lockstep batching, no scheduler or queue",
                          "distribution contract: exact speculative sampling on toy models"]})
print(f"wrote {len(rows)} rows to {path}")
