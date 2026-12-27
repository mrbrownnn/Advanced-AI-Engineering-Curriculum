"""Lab A experiment 2: the opening in the wall moves and nobody tells the agent.

    python experiments/run_wall_move.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from accounting import median_steps, steps_to_target  # noqa: E402
from agent import DynaQ  # noqa: E402
from gridworld import GAP_MOVED, GAP_RIGHT, Grid  # noqa: E402
from runner import train  # noqa: E402

GAMMA, EPSILON, SEEDS, HOLD = 0.95, 0.3, 10, 4
CHANGE_AT, AFTER = 2000, 5000
ALPHAS, PLANNING, WINDOWS = (0.1, 0.5), (0, 5, 20, 50), (None, 1)
CELL_BELOW_OLD_GAP, UP = 4 * 9 + 8, 0      # this pair led through the old opening
CELL_ABOVE_OLD_GAP = 3 * 9 + 8

before_target = 0.9 * Grid(GAP_RIGHT).best_return(GAMMA)
after_target = 0.9 * Grid(GAP_MOVED).best_return(GAMMA)
rows, table = [], {}
for alpha in ALPHAS:
    for n in PLANNING:
        for window in WINDOWS if n else (None,):
            first, again, stale = [], [], []
            for seed in range(SEEDS):
                env = Grid(GAP_RIGHT, new_map=GAP_MOVED, change_at=CHANGE_AT, seed=seed)
                agent = DynaQ(env.n_states, env.n_actions, n, alpha, GAMMA, EPSILON, window, seed)
                curve = train(agent, env, CHANGE_AT + AFTER)
                old = [p for p in curve if p[0] <= CHANGE_AT]
                first.append(steps_to_target(old, before_target, hold=HOLD))
                again.append(steps_to_target(curve, after_target, since=CHANGE_AT, hold=HOLD))
                stale.append(agent.model.probability(CELL_BELOW_OLD_GAP, UP, CELL_ABOVE_OLD_GAP) if n else None)
                rows.append({"alpha": alpha, "n": n, "window": window, "seed": seed, "first": first[-1],
                             "recovery": again[-1], "final_return": curve[-1][1],
                             "model_probability_of_old_gap": stale[-1]})
            known = [p for p in stale if p is not None]
            table[f"alpha {alpha} / n {n} / window {window}"] = {
                "median_first": median_steps(first), "median_recovery": median_steps(again),
                "not_recovered": again.count(None),
                "mean_model_probability_of_old_gap": sum(known) / len(known) if known else None}

for key, r in table.items():
    p = r["mean_model_probability_of_old_gap"]
    print(f"{key:34s} first {str(r['median_first']):>6s}  recovery {str(r['median_recovery']):>7s}  "
          f"not recovered {r['not_recovered']:2d}/{SEEDS}  model still believes in the old gap: "
          f"{'no model' if p is None else format(p, '.2f')}")
path = labkit.write_run(LAB, "wall-move", rows, {
    "question": "How many real steps does each method need after its model has become stale?",
    "workload": {"configuration": f"deterministic 6x9 grid, {SEEDS} seeds, change before real step {CHANGE_AT}, "
                                  f"{AFTER} real steps after it, epsilon {EPSILON}"},
    "aggregated_metrics": table,
    "known_limitations": ["one map change that keeps the optimal path length", "recovery is limited by epsilon-greedy "
                          "exploration as well as by the model", "recovery is censored after "
                          f"{AFTER} real steps"]})
print(f"wrote {len(rows)} rows to {path}")
