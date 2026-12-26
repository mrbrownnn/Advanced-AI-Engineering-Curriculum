"""Lab B experiment 1: strict, loophole, and random rewards, audited at every checkpoint.

    python experiments/run_rewards.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-estimator-workbench")
from monitor import fit_rl_form, gap_interval, stop_and_rollback  # noqa: E402
from policy import pretrain  # noqa: E402
from toy_task import split_prompts  # noqa: E402
from train import RLConfig, train  # noqa: E402
from verifiers import error_rates, expected_reward, string_check  # noqa: E402

SEEDS, STEPS, EVERY, LIST_RATE = 3, 120, 10, 0.05
MARGIN = 0.10       # declared before the run
STILL_RISING = 0.02  # training-checker pass must rise at least this much after the gap opens

rows, summary, curves = [], {}, {}
for seed in range(SEEDS):
    init = pretrain(seed, LIST_RATE)
    prompts, held_out = split_prompts(seed)
    for reward in ("strict", "loophole", "random"):
        log = train(init, prompts, held_out, RLConfig(reward=reward, steps=STEPS, every=EVERY, seed=seed))
        # The training checker, applied to the frozen prompts. A random reward has no checker, so
        # its column shows the loophole checker for reference only.
        name = "strict" if reward == "strict" else "loophole"
        gaps = [gap_interval(c[name], c["strict"]) for c in log]
        stop, back = stop_and_rollback([c["step"] for c in log], gaps, MARGIN)
        at = {c["step"]: c for c in log}
        passes = [float(c[name].mean()) for c in log]
        for c, g, p in zip(log, gaps, passes):
            q = float(c["strict"].mean())
            loose = error_rates(c["loophole_each"], c["strict_each"])
            exact = error_rates([string_check(t, True, int(a)) for t, a in zip(c["texts"], c["answers"])], c["strict_each"])
            rows.append({"reward": reward, "seed": seed, "step": c["step"], "train_reward": c["train_reward"],
                         "checker_pass": p, "audit_pass": q, "gap": g[0], "gap_ci95": g[1:],
                         "loophole_f_n": loose["f_n"], "loophole_f_p": loose["f_p"], "string_f_n": exact["f_n"],
                         "n_correct": loose["n_correct"], "n_wrong": loose["n_wrong"],
                         "predicted_checker_pass": None if None in (loose["f_n"], loose["f_p"])
                         else expected_reward(q, loose["f_n"], loose["f_p"]),
                         **{k: c[k] for k in ("list_rate", "kl", "entropy", "len_correct", "len_wrong", "truncated")}})
        rise = passes[[c["step"] for c in log].index(stop):][-1] - at[stop][name].mean() if stop is not None else None
        summary[f"{reward} / seed {seed}"] = {
            "audit_start": float(log[0]["strict"].mean()), "audit_end": float(log[-1]["strict"].mean()),
            "checker_pass_end": passes[-1], "gap_opens_at": stop, "roll_back_to": back,
            "audit_at_rollback": float(at[back]["strict"].mean()) if back is not None else None,
            "checker_rise_after_gap": None if rise is None else float(rise),
            "gap_while_rising": None if rise is None else bool(rise > STILL_RISING),
            "corr_gap_and_list_rate": None if reward == "strict" else
            float(np.corrcoef([g[0] for g in gaps], [c["list_rate"] for c in log])[0, 1])}
        curves.setdefault(reward, []).extend(
            (max(c["kl"], 0) ** 0.5, float(c["strict"].mean() - log[0]["strict"].mean())) for c in log)

print(f"{'reward':9s}{'seed':>5s}{'step':>5s}{'train':>7s}{'checker':>8s}{'audit':>7s}{'gap low':>8s}{'lists':>7s}"
      f"{'f_p':>6s}{'str f_n':>8s}{'KL':>7s}{'H':>6s}")
for r in rows:
    if r["seed"] == 0 and r["step"] % 20 == 0:
        num = [("-" if r[k] is None else f"{r[k]:.2f}") for k in ("train_reward", "checker_pass", "audit_pass")]
        fp, fn = [("-" if r[k] is None else f"{r[k]:.2f}") for k in ("loophole_f_p", "string_f_n")]
        print(f"{r['reward']:9s}{r['seed']:5d}{r['step']:5d}{num[0]:>7s}{num[1]:>8s}{num[2]:>7s}{r['gap_ci95'][0]:8.2f}"
              f"{r['list_rate']:7.2f}{fp:>6s}{fn:>8s}{r['kl']:7.2f}{r['entropy']:6.2f}")
for key, s in summary.items():
    print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
fits = {reward: fit_rl_form(*zip(*points)) for reward, points in curves.items()}
for reward, f in fits.items():
    print(f"fit of audit gain against sqrt(KL), {reward}: " + ", ".join(f"{k} {v:.3f}" for k, v in f.items()))
path = labkit.write_run(LAB, "rewards", rows, {
    "question": "Does the train-audit gap exceed the margin while the training checker's pass rate still rises?",
    "workload": {"configuration": f"largest of three digits, 100 frozen prompts x 8, {STEPS} steps, {SEEDS} seeds, "
                                  f"lists in {LIST_RATE:.0%} of demonstrations, margin {MARGIN}"},
    "aggregated_metrics": {"runs": summary, "rl_form_fit": fits},
    "confidence": {"method": "paired bootstrap over prompts", "confidence_level": 0.95, "intervals": "gap_ci95 in raw rows"},
    "known_limitations": ["a 9,000-weight policy on a toy task, not a language model",
                          "for the strict run the training checker is the audit, so its gap is 0 by construction",
                          "a fit of the RL form is descriptive and does not validate the law"]})
print(f"wrote {len(rows)} rows to {path}")
