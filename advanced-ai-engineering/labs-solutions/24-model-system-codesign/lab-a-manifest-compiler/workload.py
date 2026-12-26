"""Reference: a matched workload generator (Lesson 24.5)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Request:
    id: int
    kind: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int


def iid_workload(contract: dict, n: int, seed: int) -> list[Request]:
    """Provided baseline: every request draws its class and lengths independently."""
    rng = np.random.default_rng(seed)
    names = list(contract["classes"])
    kinds = rng.choice(names, n, p=[contract["classes"][k]["share"] for k in names])
    arrivals = rng.exponential(1 / contract["rate_per_s"], n).cumsum()
    out = []
    for i, kind in enumerate(kinds):
        c = contract["classes"][kind]
        size = [max(1, round(float(rng.lognormal(np.log(c[f"mean_{x}"]) - c[f"sigma_{x}"] ** 2 / 2, c[f"sigma_{x}"]))))
                for x in ("prompt", "output")]
        out.append(Request(i, str(kind), float(arrivals[i]), *size))
    return out


def _counts(contract, n):
    """Largest-remainder rounding."""
    exact = {k: n * c["share"] for k, c in contract["classes"].items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: out[k] - exact[k])[: n - sum(out.values())]:
        out[k] += 1
    return out


def _quantiles(mean, sigma, n):
    """The n mid-quantiles of the lognormal: a fixed set, whatever the seed."""
    z = norm.ppf((np.arange(n) + 0.5) / n)
    return np.maximum(1, np.rint(np.exp(np.log(mean) - sigma**2 / 2 + sigma * z))).astype(int)


def matched_workload(contract: dict, n: int, seed: int) -> list[Request]:
    rng = np.random.default_rng(seed)
    rows = []
    for kind, count in _counts(contract, n).items():
        c = contract["classes"][kind]
        prompts = rng.permutation(_quantiles(c["mean_prompt"], c["sigma_prompt"], count))
        outputs = rng.permutation(_quantiles(c["mean_output"], c["sigma_output"], count))
        rows += [(kind, int(p), int(o)) for p, o in zip(prompts, outputs)]
    order = rng.permutation(n)
    arrivals = rng.exponential(1 / contract["rate_per_s"], n).cumsum()
    return [Request(i, rows[j][0], float(arrivals[i]), rows[j][1], rows[j][2]) for i, j in enumerate(order)]


def cdf_gap(a: list[float], b: list[float]) -> float:
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b)).max())


def length_gaps(a: list[Request], b: list[Request]) -> dict[str, float]:
    gaps, mix = {}, 0.0
    for kind in sorted({r.kind for r in a} | {r.kind for r in b}):
        x, y = [r for r in a if r.kind == kind], [r for r in b if r.kind == kind]
        mix = max(mix, abs(len(x) / len(a) - len(y) / len(b)))
        for field in ("prompt", "output"):
            u, v = ([getattr(r, field + "_tokens") for r in rs] for rs in (x, y))
            gaps[f"{kind}/{field}"] = cdf_gap(u, v) if u and v else 1.0
    return {**gaps, "mix": mix}


def is_matched(a: list[Request], b: list[Request], tolerance: float) -> bool:
    return max(length_gaps(a, b).values()) <= tolerance
