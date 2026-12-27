"""Per-call latency: predicted from parts, measured by stage, summarized by quantile."""
from __future__ import annotations

import math


def prefix_tokens(images: int, side: int, patch: int, text: int, proprio: int = 0) -> int:
    if side % patch:
        raise ValueError(f"side {side} is not a multiple of patch {patch}")
    return images * (side // patch) ** 2 + text + proprio


def call_time(pre: float, prefill: float, token: float, dims: int, chunk: int) -> float:
    return pre + prefill + dims * chunk * token


def blocking_rate(call: float, chunk: int, hz: float) -> float:
    return chunk / (call + chunk / hz)


def max_rate(call: float, chunk: int) -> float:
    return chunk / call


def smallest_chunk(pre: float, prefill: float, token: float, dims: int, hz: float) -> int | None:
    spare = 1 / hz - dims * token          # what each action leaves over for the fixed cost
    if spare <= 0:
        return None
    chunk = max(1, math.ceil((pre + prefill) / spare - 1e-9))
    return chunk


def quantile(values, q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered) - 1e-9) - 1)]


def timed_call(model, scheme: str, chunk: int, dims: int, clock) -> dict[str, float]:
    if scheme not in ("tokens", "head"):
        raise ValueError(f"unknown scheme {scheme!r}")
    marks = [clock()]
    frames = model.capture()
    marks.append(clock())
    patches = model.preprocess(frames)
    marks.append(clock())
    state = model.prefill(patches)
    marks.append(clock())
    if scheme == "tokens":
        for _ in range(dims * chunk):
            model.decode_token(state)
    else:
        model.head(state, chunk)
    marks.append(clock())
    stages = ("capture", "preprocess", "prefill", "action")
    out = {s: b - a for s, a, b in zip(stages, marks, marks[1:])}
    out["total"] = marks[-1] - marks[0]
    return out
