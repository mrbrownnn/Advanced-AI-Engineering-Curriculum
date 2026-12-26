"""Lab D, part 1: synthetic share at equal training tokens.

    python experiments/run_mixtures.py [seeds] [unique real records ...]
    python experiments/run_mixtures.py 20 60 100 200
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import mixtures as M  # noqa: E402
from world import Classifier, draw, generate, judge, real_records, true_p  # noqa: E402

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
BUDGET, SHARES = 120_000, (0.0, 0.1, 0.3, 0.6)            # about 400 real records
WORKLOADS = {f"{u} unique real records": u for u in map(int, sys.argv[2:] or (40, 400))}
JUDGES, ROUNDS = ("independent", "correlated"), (1, 3)


def evaluate(records, anchor):
    x, y, s = anchor
    model = Classifier().fit(np.array([r["x"] for r in records]), [r["y"] for r in records])
    ok = (model.proba(x) > 0.5) == y
    return float(ok.mean()), float(ok[s == 1].mean())


rows = []
for name, unique in WORKLOADS.items():
    for seed in range(SEEDS):
        rng = np.random.default_rng([seed, unique])
        real = real_records(rng, unique)
        ax, asl = draw(rng, 6000)                         # the real-data anchor: never used for generation
        anchor = (ax, rng.random(6000) < true_p(ax), asl)
        base = evaluate(M.compose(real, [], BUDGET, 0.0, seed), anchor)
        for kind in JUDGES:
            seeds_, history = real, list(real)
            for round_ in range(1, max(ROUNDS) + 1):
                raw = generate(rng, seeds_, 400, round_)
                kept = judge(rng, raw, seeds_, kind)
                history += kept
                audit = np.mean([(true_p(r["x"])[0] > 0.5) == r["y"] for r in kept])
                if round_ in ROUNDS:
                    nov = M.novelty([r["x"] for r in kept], ax[asl == 1][:200], 0.5)
                    problems = len(M.ancestry_errors(history))
                    for share in SHARES[1:]:
                        mix = M.compose(real, kept, BUDGET, share, seed)
                        mean, rare = evaluate(mix, anchor)
                        rows.append({"workload": name, "seed": seed, "judge": kind, "round": round_, "share_tokens": share,
                                     "share_examples": M.synthetic_share(mix, "examples"), "mean": mean, "rare": rare,
                                     "d_mean": mean - base[0], "d_rare": rare - base[1], "base_mean": base[0], "base_rare": base[1],
                                     "rejected": 1 - len(kept) / len(raw), "label_ok": float(audit),
                                     "rare_covered": nov["real_covered"], "ancestry_errors": problems})
                seeds_ = kept

summary = {}
for name in WORKLOADS:
    sub = [r for r in rows if r["workload"] == name]
    print(f"\n{name}: real-only mean {np.mean([r['base_mean'] for r in sub]):.3f}, rare slice {np.mean([r['base_rare'] for r in sub]):.3f}")
    print(f"{'judge':12s} rnd share | {'d mean (95% CI)':>22s} | {'d rare (95% CI)':>22s} | rejected labels ok  rare area covered")
    for kind in JUDGES:
        for round_ in ROUNDS:
            for share in SHARES[1:]:
                c = [r for r in sub if (r["judge"], r["round"], r["share_tokens"]) == (kind, round_, share)]
                out, text = {}, ""
                for k in ("d_mean", "d_rare"):
                    v = np.array([r[k] for r in c])
                    half = 2.09 * v.std(ddof=1) / len(v) ** 0.5
                    out[k] = [round(float(v.mean()), 4), round(float(half), 4)]
                    text += f"| {v.mean():+13.3f} +- {half:.3f} "
                out |= {k: round(float(np.mean([r[k] for r in c])), 3) for k in ("rejected", "label_ok", "rare_covered", "share_examples")}
                summary[f"{name}/{kind}/round{round_}/{share}"] = out
                print(f"{kind:12s} {round_:3d} {share:5.1f} {text}| {out['rejected']:8.2f} {out['label_ok']:9.2f} {out['rare_covered']:10.2f}")

path = labkit.write_run(LAB, "mixtures", rows, {
    "question": "At equal training tokens, what does a synthetic share do to the anchor mean and the rare slice?",
    "workload": {"configuration": f"{SEEDS} seeds; {BUDGET} tokens; shares {SHARES}; judges {JUDGES}; recursion rounds {ROUNDS}"},
    "aggregated_metrics": summary,
    "confidence": {"method": "t interval on paired seed differences from real-only (2.09 = t for 20 seeds)", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["toy Gaussian generator, not a language model", "a one-Gaussian-per-class generator cannot represent the rare mode"],
})
print(f"wrote {path}")
