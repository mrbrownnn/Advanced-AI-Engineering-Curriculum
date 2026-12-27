"""Lab A experiment 1: two schedules x three targets, trained and sampled with matching contracts.

    python experiments/run_training.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from common import baselines, measure, replicate, show  # noqa: E402
from network import as_predictor, train  # noqa: E402
from objective import bucket_means  # noqa: E402
from reverse import reverse_chain  # noqa: E402
from schedules import add_noise, alpha_bar, cosine_betas, linear_betas, snr  # noqa: E402
from targets import make_target  # noqa: E402
from toy import DATA, exact_predictor, text_scatter  # noqa: E402

rows, summary = [], {}
for name, m in baselines().items():
    show(name, m)
    summary[name] = m


def lowest_loss(abar, kind, rng):
    """Loss of the perfect denoiser per bucket: this part of the loss cannot be trained away."""
    t = np.arange(5, 1000, 10)
    loss, exact = [], exact_predictor(DATA, abar, kind)
    for i in t:
        x0, eps = DATA.sample(500, rng), rng.standard_normal((500, 2))
        loss.append(((exact(add_noise(x0, eps, abar[i]), i) - make_target(kind, x0, eps, abar[i])) ** 2).mean())
    return bucket_means(t, np.array(loss), 1000)


for schedule, make in (("linear", linear_betas), ("cosine", cosine_betas)):
    betas = make()
    abar = alpha_bar(betas)
    summary[f"{schedule} schedule"] = {"terminal_abar": float(abar[-1]), "first_t_with_snr_below_1": int(np.argmax(snr(abar) < 1)) + 1,
                                       "steps_with_abar_below_0.01": int((abar < 0.01).sum())}
    print(schedule, summary[f"{schedule} schedule"])
    rows += [{"kind": "schedule", "schedule": schedule, "t": int(i) + 1, "abar": float(abar[i]),
              "log_snr": float(np.log(snr(abar[i])))} for i in range(0, 1000, 9)]
    for kind in ("epsilon", "sample", "v_prediction"):
        net, t, loss = train(DATA, abar, kind)
        x = replicate(lambda n, rng: reverse_chain(as_predictor(net), betas, kind, n, rng))
        m = measure(x)
        got, floor = bucket_means(t, loss, 1000), lowest_loss(abar, kind, np.random.default_rng(2))
        cell = f"{schedule} / {kind}"
        show(cell, m)
        print("   loss by t bucket    ", got.round(4), "\n   lowest possible loss", floor.round(4))
        summary[cell] = m
        rows.append({"kind": "cell", "schedule": schedule, "target": kind, **m, "loss_by_bucket": got.tolist(),
                     "lowest_loss_by_bucket": floor.tolist(), "first_200_samples": x[:200].round(3).tolist()})
print("data\n" + text_scatter(DATA.sample(2000, np.random.default_rng(3))))
print("last cell\n" + text_scatter(x[:2000]))
path = labkit.write_run(LAB, "training", rows, {
    "question": "Do matching contracts reproduce the data for each schedule and target?",
    "workload": {"configuration": "2-D mixture, MLP 3x128, 2500 steps, T=1000, full reverse chain"},
    "aggregated_metrics": summary,
    "confidence": {"method": "sd over 3 sampling replicates of 2000 points", "confidence_level": None, "intervals": {}},
    "known_limitations": ["one training seed per cell: differences between cells may be training noise",
                          "toy 2-D data; no result here ranks targets for images"]})
print(f"wrote {len(rows)} rows to {path}")
