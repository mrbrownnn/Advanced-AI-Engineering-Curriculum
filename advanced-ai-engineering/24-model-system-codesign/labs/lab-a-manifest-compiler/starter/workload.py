"""A matched workload generator (Lesson 24.5).

"Matched" means that two candidates see the same request population and the same arrival
process. A generator is matched when changing the seed changes the order of requests and
their arrival times, but not the length distribution beyond a declared tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    id: int
    kind: str            # a key of contract["classes"]
    arrival_s: float
    prompt_tokens: int   # >= 1
    output_tokens: int   # >= 1


def iid_workload(contract: dict, n: int, seed: int) -> list[Request]:
    """PROVIDED baseline: every request draws its class and lengths independently."""
    import numpy as np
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


def matched_workload(contract: dict, n: int, seed: int) -> list[Request]:
    """n requests, sorted by arrival, with ids 0..n-1 in arrival order.

    - Class counts equal n * share, rounded so that they sum to n.
    - Lengths follow the contract's lognormal (arithmetic mean mean_x, log-space sigma_x) and have
      the same distribution for every seed.
    - Prompt and output length are independent, and so are length and arrival order.
    - Arrivals are open-loop Poisson at rate_per_s. They do change with the seed.
    Same seed, same list.
    """
    raise NotImplementedError("HINT: which parts of the draw may the seed control, and which must it not?")


def cdf_gap(a: list[float], b: list[float]) -> float:
    """Largest absolute difference between two empirical CDFs, from 0 to 1. Handles ties."""
    raise NotImplementedError("HINT: evaluate both CDFs at every observed value.")


def length_gaps(a: list[Request], b: list[Request]) -> dict[str, float]:
    """{"<kind>/prompt": gap, "<kind>/output": gap, "mix": largest class-share difference}.

    A class missing from one side has gap 1.0.
    """
    raise NotImplementedError("HINT: a pooled gap can hide a class that moved.")


def is_matched(a: list[Request], b: list[Request], tolerance: float) -> bool:
    """True when every entry of length_gaps is at most the tolerance."""
    raise NotImplementedError("HINT: one bad entry is enough.")
