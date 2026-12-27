"""Per-call latency: predicted from parts, measured by stage, summarized by quantile.

All times in one call share one unit. The rate functions need seconds and Hz (Lesson WM4.4).
"""
from __future__ import annotations


def prefix_tokens(images: int, side: int, patch: int, text: int, proprio: int = 0) -> int:
    """Tokens processed before the first action token, one token per patch (Lesson WM4.3).

    Raises ValueError if `side` is not a multiple of `patch`.
    """
    raise NotImplementedError("HINT: which terms grow with the number of cameras?")


def call_time(pre: float, prefill: float, token: float, dims: int, chunk: int) -> float:
    """t_call when `chunk` actions of `dims` values are decoded token by token."""
    raise NotImplementedError("HINT: how many serial passes does one chunk need?")


def blocking_rate(call: float, chunk: int, hz: float) -> float:
    """Average actions per second when the next call waits for the chunk to finish."""
    raise NotImplementedError("HINT: one cycle is a call plus the time to execute its chunk.")


def max_rate(call: float, chunk: int) -> float:
    """Highest sustainable controller rate in Hz when calls run back to back."""
    raise NotImplementedError("HINT: how many actions arrive per call, and how often?")


def smallest_chunk(pre: float, prefill: float, token: float, dims: int, hz: float) -> int | None:
    """Smallest chunk whose max_rate is at least `hz`, or None if no chunk size is enough."""
    raise NotImplementedError("HINT: write t_call <= H / f and solve for H. What if each action costs more than 1 / f?")


def quantile(values, q: float) -> float:
    """Nearest rank: the smallest observed value with at least a share q of the values at or below it."""
    raise NotImplementedError("HINT: it is one of the observed values. No interpolation.")


def timed_call(model, scheme: str, chunk: int, dims: int, clock) -> dict[str, float]:
    """Run one full call and time its stages with `clock` (a function that returns a time).

    Order: capture, preprocess, prefill, then the action stage. The action stage is `dims * chunk`
    calls of model.decode_token(state) for scheme "tokens", or one model.head(state, chunk) for "head".
    Any other scheme raises ValueError. See stand_in.StandIn for the model's methods.
    Returns {"capture", "preprocess", "prefill", "action", "total"}. The total runs from before the
    capture to after the last action value, and the four stages add up to it.
    """
    raise NotImplementedError("HINT: adjacent stages share one clock reading, so no time falls between them.")
