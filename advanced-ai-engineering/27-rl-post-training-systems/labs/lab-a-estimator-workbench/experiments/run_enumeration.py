"""Lab A experiment 1: what does each estimator compute on average? Exact, no sampling.

    python experiments/run_enumeration.py
"""
import json
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from enumeration import compare, estimator_moments, true_gradient  # noqa: E402
from estimators import gae, group_adv, loo_adv  # noqa: E402
from tiny_policy import MAX_LEN, exact_values  # noqa: E402

fixture = json.loads((LAB / "fixtures" / "tiny.json").read_text())
theta = np.array(fixture["theta"])
binary, graded = ({tuple(map(int, k.split())): v for k, v in fixture[name].items()} for name in ("reward", "graded"))


def per_response(fn):
    """The same scalar on every token of a response."""
    return lambda members, scores: np.repeat(np.asarray(fn(scores))[:, None], MAX_LEN, axis=1)


def one_group(s):
    return np.zeros(len(s), int)


def critic(values, lam):
    """GAE with a final reward only, and one critic value per state."""
    def advantage(members, scores):
        r, v, m = (np.zeros((len(members), MAX_LEN)) for _ in range(3))
        for i, y in enumerate(members):
            n = len(y.tokens)
            m[i, :n], v[i, :n], r[i, n - 1] = 1, np.asarray(values)[list(y.states)], scores[i]
        return gae(r, v, m, 1.0, lam)
    return advantage


raw = per_response(lambda s: s)
loo = per_response(lambda s: loo_adv(s, one_group(s)))
center = per_response(lambda s: group_adv(s, one_group(s), std_kind="none"))
sample = per_response(lambda s: group_adv(s, one_group(s)))
population = per_response(lambda s: group_adv(s, one_group(s), std_kind="population"))
rough, exact = fixture["rough_critic"], exact_values(theta, binary)
SUM = "seq-mean-token-sum"
CASES = [("no baseline", 3, raw, SUM, "binary"), ("leave-one-out", 3, loo, SUM, "binary"),
         ("group mean", 3, center, SUM, "binary"),
         ("group mean, sample std", 3, sample, SUM, "binary"), ("group mean, population std", 3, population, SUM, "binary"),
         ("group mean, sample std", 3, sample, SUM, "graded"), ("group mean, population std", 3, population, SUM, "graded"),
         ("leave-one-out", 3, loo, "seq-mean-token-mean", "binary"), ("leave-one-out", 3, loo, "token-mean", "binary"),
         *[(f"GAE lambda={lam}, rough critic", 1, critic(rough, lam), SUM, "binary") for lam in (0.0, 0.5, 0.95, 1.0)],
         *[(f"GAE lambda={lam}, exact critic", 1, critic(exact, lam), SUM, "binary") for lam in (0.0, 1.0)]]

rows = []
for name, g, advantage, mode, kind in CASES:
    reward = {"binary": binary, "graded": graded}[kind]
    mean, var = estimator_moments(theta, reward, g, advantage, mode)
    c = {k: float(v) for k, v in compare(mean, true_gradient(theta, reward)).items()}
    noise = float((var * g) ** 0.5 / np.linalg.norm(mean))      # per response, relative to the signal
    rows.append({"estimator": name, "group": g, "aggregation": mode, "reward": kind, **c, "relative_noise": noise,
                 "mean_gradient": mean.round(12).tolist()})
    print(f"{name:30s} G={g} {mode:20s} {kind:7s} scale {c['scale']:.4f}  cosine {c['cosine']:.4f}  "
          f"residual {c['residual']:.4f}  noise/signal {noise:.1f}")
path = labkit.write_run(LAB, "enumeration", rows, {
    "question": "Which estimators are the policy gradient, a rescaled one, or a different direction?",
    "workload": {"configuration": "15 responses, lengths 1-3, fixtures/tiny.json, every group enumerated"},
    "aggregated_metrics": {f"{r['estimator']} / {r['aggregation']} / {r['reward']}":
                           {k: r[k] for k in ("scale", "cosine", "residual", "relative_noise")} for r in rows},
    "known_limitations": ["one policy and two reward tables; the size of a bias is specific to them",
                          "ratio 1 everywhere, so clipping plays no part"]})
print(f"wrote {len(rows)} rows to {path}")
