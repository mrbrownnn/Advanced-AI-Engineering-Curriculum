"""Provided. Trains one variant and measures it on fixed held-out sequences."""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_openloop import rolling_error  # noqa: E402
from evaluate import energy_score, error_by_horizon, linear_probe_r2, open_loop  # noqa: E402
from losses import categorical_kl  # noqa: E402
from rssm import Config  # noqa: E402
from train import train  # noqa: E402
from world import OBJECT, POSITION, random_actions, simulate  # noqa: E402

CONTEXT, STEPS, HORIZONS, LAGS, N = 5, 56, (1, 5, 15, 50), (5, 15, 30, 50), 256
DROP = 6                       # every held-out sequence drops the object at this step


def held_out(seed=1234):
    gen = torch.Generator().manual_seed(seed)
    actions = random_actions(N, STEPS, gen, p_ask=0.0)
    actions[:, DROP, 1] = 1
    actions[:, list(LAGS), 2] = 1
    return simulate(actions, gen)


def measure(cfg: Config, seed: int, updates: int) -> tuple[dict, list]:
    """One trained model. Returns (metrics, training log)."""
    model, log, seconds = train(cfg, seed, updates)
    return {**evaluate_model(model, seed), "train_seconds": seconds}, log


@torch.no_grad()
def evaluate_model(model, seed: int) -> dict:
    batch, gen = held_out(), torch.Generator().manual_seed(seed)
    frames, rewards = open_loop(model, batch, CONTEXT, gen, samples=8)
    truth = batch.obs[:, CONTEXT:]
    after_drop, y = frames[:, :, DROP - CONTEXT, OBJECT], batch.obs[:, DROP, OBJECT]
    sq = lambda pred: float(((pred - y[:, None]) ** 2).sum(-1).mean())
    state = model.observe(batch.obs, batch.actions, gen)
    half, hz = N // 2, torch.cat([state["h"], state["z"]], -1)

    def probe(x, target):
        cut = lambda v, part: v[part].flatten(0, 1)
        first, last = slice(0, half), slice(half, None)
        return linear_probe_r2(cut(x, first), cut(target, first), cut(x, last), cut(target, last))

    rolling = rolling_error(model, batch, 30, gen)
    return {
        "position_error": error_by_horizon(frames[..., POSITION], truth[..., POSITION], HORIZONS),
        "rolling_error": {H: rolling[H - 1] for H in (1, 5, 15, 30)},
        "drop_energy_score": energy_score(after_drop, y),
        "drop_mse_one_sample": sq(after_drop), "drop_mse_mean_of_8": sq(after_drop.mean(1, keepdim=True)),
        "recall_accuracy": {lag: float((rewards[:, :, lag - CONTEXT].sign() == batch.cue[:, None]).float().mean())
                            for lag in LAGS},
        "kl_nats_per_step": float(categorical_kl(state["post"], state["prior"]).mean()),
        "probe_r2": {"x from z": probe(state["z"], batch.x), "x from h and z": probe(hz, batch.x),
                     "object from z": probe(state["z"], batch.side), "object from h and z": probe(hz, batch.side)}}


def mean_over_seeds(runs: list[dict]) -> dict:
    out = {}
    for key, value in runs[0].items():
        cells = [r[key] for r in runs]
        out[key] = mean_over_seeds(cells) if isinstance(value, dict) else sum(cells) / len(cells)
    return out


def show(d: dict) -> str:
    return "  ".join(f"{k}: {v:.2f}" for k, v in d.items())
