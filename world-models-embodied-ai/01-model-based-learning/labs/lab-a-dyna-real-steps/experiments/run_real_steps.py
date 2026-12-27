"""Lab A experiment 1: real steps to target on a fixed map.

    python experiments/run_real_steps.py
"""
import pathlib
import random
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from accounting import median_steps, steps_to_target, update_budget  # noqa: E402
from agent import DynaQ  # noqa: E402
from gridworld import GAP_RIGHT, Grid  # noqa: E402
from runner import train  # noqa: E402

GAMMA, EPSILON, STEPS, SEEDS, HOLD = 0.95, 0.3, 2500, 20, 4
SLIPS, ALPHAS, PLANNING = (0.0, 0.1, 0.3), (0.1, 0.5), (0, 5, 20, 50)

rows, table, by_seed = [], {}, {}
for slip in SLIPS:
    target = 0.9 * Grid(GAP_RIGHT, slip).best_return(GAMMA)
    for alpha in ALPHAS:
        for n in PLANNING:
            took, start = [], time.process_time()
            for seed in range(SEEDS):
                env = Grid(GAP_RIGHT, slip, seed=seed)
                agent = DynaQ(env.n_states, env.n_actions, n, alpha, GAMMA, EPSILON, seed=seed)
                curve = train(agent, env, STEPS)
                took.append(steps_to_target(curve, target, hold=HOLD))
                rows.append({"slip": slip, "alpha": alpha, "n": n, "seed": seed, "target": target,
                             "steps_to_target": took[-1], "final_return": curve[-1][1]})
            cpu = (time.process_time() - start) / SEEDS
            mid = median_steps(took)
            by_seed[slip, alpha, n] = took
            table[f"slip {slip} / alpha {alpha} / n {n}"] = {
                "median_real_steps": mid, "censored_seeds": took.count(None),
                "updates_at_median": None if mid is None else int(update_budget(mid, n)[0]),
                "cpu_s_per_1000_real_steps": cpu / STEPS * 1000}

for key, r in table.items():
    print(f"{key:32s} real steps {str(r['median_real_steps']):>7s}  censored {r['censored_seeds']:2d}/{SEEDS}  "
          f"updates {str(r['updates_at_median']):>7s}  cpu s/1000 steps {r['cpu_s_per_1000_real_steps']:.3f}")

def ratio(slow, fast):
    """Median real steps of Q-learning over Dyna-Q, or None if a median is censored."""
    a, b = median_steps(slow), median_steps(fast)
    return a / b if a and b else None


ratios, rng = {}, random.Random(0)
for slip in SLIPS:
    # Each method gets its better alpha.
    best = {n: min((by_seed[slip, a, n] for a in ALPHAS), key=lambda t: median_steps(t) or float("inf"))
            for n in PLANNING}
    for n in PLANNING[1:]:
        draws = [ratio(rng.choices(best[0], k=SEEDS), rng.choices(best[n], k=SEEDS)) for _ in range(2000)]
        kept = sorted(d for d in draws if d is not None)
        ratios[f"slip {slip} / n {n}"] = {"ratio": ratio(best[0], best[n]), "low": kept[int(0.025 * len(kept))],
                                         "high": kept[int(0.975 * len(kept))], "censored_draws": 2000 - len(kept)}
        r = ratios[f"slip {slip} / n {n}"]
        print(f"slip {slip}: Q-learning / Dyna-Q(n={n}) real steps = {r['ratio']:.1f}  "
              f"[{r['low']:.1f}, {r['high']:.1f}]")
path = labkit.write_run(LAB, "real-steps", rows, {
    "question": "How many real steps does planning save, and does slip change the saving?",
    "workload": {"configuration": f"6x9 grid, {SEEDS} seeds, {STEPS} real steps, epsilon {EPSILON}, gamma {GAMMA}, "
                                  f"target 0.9 x optimal return held for {HOLD} evaluations"},
    "aggregated_metrics": {"table": table, "saving_ratio": ratios},
    "confidence": {"method": "percentile bootstrap over seeds, medians resampled separately per method",
                   "confidence_level": 0.95, "intervals": "inside saving_ratio"},
    "known_limitations": ["one small map", "alpha chosen from two values on the same seeds",
                          "resolution is one evaluation, 25 real steps", "CPU time is of plain Python tables"]})
print(f"wrote {len(rows)} rows to {path}")
